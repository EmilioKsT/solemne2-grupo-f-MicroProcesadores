"""Evalúa el modelo y el baseline sobre los ensayos reales etiquetados.

Cada CSV de captura de --ensayos-dir se limpia y ventanea por separado. Una
ventana toma la etiqueta de la bitácora solo si cae completa dentro de un
intervalo; el resto se excluye. Requiere haber corrido train.py antes.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from features import MIN_FILAS, cargar_csv, construir_ventanas, limpiar, puntuar

RAIZ = Path(__file__).parent
SALIDA = RAIZ / "outputs"
BITACORA = "bitacora_ensayos.csv"
COLUMNAS_BITACORA = ["sesion", "inicio", "fin", "etiqueta", "descripcion", "responsable"]
CLASE = {"sin_actividad": 0, "movimiento": 1, "presencia_cercana": 1}
MIN_VENTANAS_TEST = 100

# Baseline: regla fija sobre las mismas ventanas
BASELINE_DIST_MIN_CM = 150

# Colores de la paleta de referencia (skill dataviz)
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
RAMPA_AZUL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]


def baseline(ventanas):
    return ((ventanas["pir_activaciones"] > 0)
            | (ventanas["dist_min"] < BASELINE_DIST_MIN_CM)).astype(int)


def leer_bitacora(path):
    if not path.exists():
        raise SystemExit(f"No existe {path}")
    bit = pd.read_csv(path)
    faltan = [c for c in COLUMNAS_BITACORA if c not in bit.columns]
    if faltan:
        raise SystemExit(f"{path}: faltan las columnas {faltan}")
    bit["inicio"] = pd.to_datetime(bit["inicio"])
    bit["fin"] = pd.to_datetime(bit["fin"])

    desconocidas = sorted(set(bit["etiqueta"]) - set(CLASE))
    if desconocidas:
        raise SystemExit(f"{path}: etiquetas desconocidas {desconocidas}. "
                         f"Válidas: {', '.join(CLASE)}")
    if (bit["fin"] <= bit["inicio"]).any():
        raise SystemExit(f"{path}: hay intervalos con fin <= inicio")
    bit = bit.sort_values("inicio").reset_index(drop=True)
    solapa = bit["inicio"].iloc[1:].values < bit["fin"].iloc[:-1].values
    if solapa.any():
        raise SystemExit(f"{path}: hay intervalos que se solapan")
    return bit


def ventanas_ensayos(directorio, ventana_s):
    capturas = sorted(p for p in directorio.glob("*.csv") if p.name != BITACORA)
    if not capturas:
        raise SystemExit(f"No hay CSV de captura en {directorio}")
    partes = []
    for p in capturas:
        df, _ = limpiar(cargar_csv(p))
        v = construir_ventanas(df, ventana_s)
        v["archivo"] = p.name
        partes.append(v)
    return pd.concat(partes, ignore_index=True), [p.name for p in capturas]


def etiquetar(ventanas, bit, ventana_s):
    ini = ventanas["ts_ventana"]
    fin = ini + pd.Timedelta(seconds=ventana_s)
    ventanas = ventanas.assign(sesion=None, etiqueta=None, cruza_borde=False)
    for _, intervalo in bit.iterrows():
        completa = (ini >= intervalo["inicio"]) & (fin <= intervalo["fin"])
        toca = (ini < intervalo["fin"]) & (fin > intervalo["inicio"])
        ventanas.loc[completa, ["sesion", "etiqueta"]] = [intervalo["sesion"], intervalo["etiqueta"]]
        ventanas.loc[toca & ~completa, "cruza_borde"] = True
    return ventanas


def metricas(y, pred, etiquetas):
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", pos_label=1, zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tasa = (pred.groupby(etiquetas).mean() * 100).round(2)
    return {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "matriz_confusion": {"filas": "real [normal, anomalo]", "columnas": "predicho [normal, anomalo]",
                             "valores": cm.tolist()},
        "tasa_alerta_por_etiqueta_pct": tasa.to_dict(),
    }


def graficar_matrices(resultados, ruta):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), facecolor=SUPERFICIE)
    clases = ["normal", "anómalo"]
    maximo = max(max(max(f) for f in m["matriz_confusion"]["valores"]) for m in resultados.values())
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("azul", RAMPA_AZUL)
    for ax, (nombre, m) in zip(axes, resultados.items()):
        cm = m["matriz_confusion"]["valores"]
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=max(maximo, 1))
        for i in range(2):
            for j in range(2):
                oscuro = cm[i][j] > 0.55 * maximo
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=14,
                        color="#ffffff" if oscuro else TINTA)
        ax.set_xticks([0, 1], clases)
        ax.set_yticks([0, 1], clases)
        ax.set_xlabel("predicho", color=TINTA_2)
        ax.set_ylabel("real", color=TINTA_2)
        ax.set_title(f"{nombre}\nP={m['precision']:.2f}  R={m['recall']:.2f}  F1={m['f1']:.2f}",
                     color=TINTA, fontsize=10)
        ax.tick_params(colors=TINTA_2, length=0)
        for lado in ax.spines.values():
            lado.set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150, facecolor=SUPERFICIE)
    plt.close(fig)


def seccion_reporte(res):
    lineas = [
        "## Test",
        "",
        f"Capturas: {', '.join(res['capturas'])}",
        "",
        f"Ventanas etiquetadas: **{res['ventanas']['etiquetadas']}** · excluidas: "
        f"{res['ventanas']['cruzan_borde']} cruzan un borde, {res['ventanas']['fuera_de_intervalos']} "
        f"fuera de intervalos, {res['ventanas']['sin_datos']} sin datos",
        "",
    ]
    if res["advertencia"]:
        lineas += [f"> {res['advertencia']}", ""]
    lineas += [
        "| Detector | Precision | Recall | F1 | TN | FP | FN | TP |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for nombre, m in res["detectores"].items():
        (tn, fp), (fn, tp) = m["matriz_confusion"]["valores"]
        lineas.append(f"| {nombre} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} "
                      f"| {tn} | {fp} | {fn} | {tp} |")
    etiquetas = sorted(res["ventanas"]["por_etiqueta"])
    lineas += [
        "",
        "Tasa de alerta por etiqueta (% de ventanas marcadas como anómalas):",
        "",
        "| Etiqueta | Ventanas | " + " | ".join(res["detectores"]) + " |",
        "|---|---|" + "---|" * len(res["detectores"]),
    ]
    for e in etiquetas:
        tasas = [f"{m['tasa_alerta_por_etiqueta_pct'].get(e, 0):.2f} %" for m in res["detectores"].values()]
        lineas.append(f"| {e} | {res['ventanas']['por_etiqueta'][e]} | " + " | ".join(tasas) + " |")
    return "\n".join(lineas) + "\n"


def agregar_a_reporte(texto, ruta):
    previo = ruta.read_text(encoding="utf-8") if ruta.exists() else ""
    previo = previo.split("\n## Test\n")[0].rstrip("\n")
    ruta.write_text(previo + "\n\n" + texto, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensayos-dir", type=Path, default=RAIZ / "data" / "ensayos")
    args = parser.parse_args()

    if not (SALIDA / "modelo.joblib").exists():
        raise SystemExit("Falta outputs/modelo.joblib: corre primero python train.py")
    modelo = joblib.load(SALIDA / "modelo.joblib")
    meta = json.loads((SALIDA / "meta.json").read_text(encoding="utf-8"))
    if meta["sklearn_version"] != sklearn.__version__:
        print(f"ADVERTENCIA: modelo entrenado con sklearn {meta['sklearn_version']}, "
              f"instalado {sklearn.__version__}")
    ventana_s = meta["ventana_s"]

    bit = leer_bitacora(args.ensayos_dir / BITACORA)
    ventanas, capturas = ventanas_ensayos(args.ensayos_dir, ventana_s)
    ventanas = etiquetar(ventanas, bit, ventana_s)

    sin_datos = ventanas["n_filas"] < MIN_FILAS
    con_etiqueta = ventanas["etiqueta"].notna()
    cruzan = ventanas["cruza_borde"] & ~con_etiqueta
    test = ventanas[con_etiqueta & ~sin_datos].reset_index(drop=True)
    if test.empty:
        raise SystemExit("Ninguna ventana cae completa dentro de un intervalo de la bitácora")

    y = test["etiqueta"].map(CLASE)
    test["score"] = puntuar(modelo, test)
    preds = {
        "modelo": (test["score"] > meta["umbral"]).astype(int),
        "baseline": baseline(test),
    }

    advertencia = None
    if len(test) < MIN_VENTANAS_TEST:
        advertencia = (f"ADVERTENCIA: solo {len(test)} ventanas etiquetadas; "
                       f"la pauta exige al menos {MIN_VENTANAS_TEST}")
        print(advertencia)

    res = {
        "version_modelo": meta["version_modelo"],
        "umbral": meta["umbral"],
        "capturas": capturas,
        "ventanas": {
            "total": len(ventanas),
            "etiquetadas": len(test),
            "cruzan_borde": int(cruzan.sum()),
            "fuera_de_intervalos": int((~con_etiqueta & ~cruzan).sum()),
            "sin_datos": int((con_etiqueta & sin_datos).sum()),
            "por_etiqueta": test["etiqueta"].value_counts().sort_index().to_dict(),
        },
        "advertencia": advertencia,
        "detectores": {nombre: metricas(y, pred, test["etiqueta"]) for nombre, pred in preds.items()},
    }

    errores = []
    for nombre, pred in preds.items():
        malas = pred != y
        e = test.loc[malas, ["ts_ventana", "archivo", "sesion", "etiqueta", "score"]].copy()
        e.insert(0, "detector", nombre)
        e.insert(1, "tipo", ["FP" if p == 1 else "FN" for p in pred[malas]])
        errores.append(e)

    SALIDA.mkdir(exist_ok=True)
    (SALIDA / "metricas_test.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.concat(errores).sort_values(["detector", "ts_ventana"]).to_csv(
        SALIDA / "errores_test.csv", index=False)
    graficar_matrices(res["detectores"], SALIDA / "matriz_confusion.png")
    agregar_a_reporte(seccion_reporte(res), SALIDA / "report.md")

    v = res["ventanas"]
    print("=" * 60)
    print(f"TEST: {v['etiquetadas']} ventanas etiquetadas de {v['total']} "
          f"(excluidas: {v['cruzan_borde']} cruzan borde, {v['fuera_de_intervalos']} fuera, "
          f"{v['sin_datos']} sin datos)")
    print(f"Por etiqueta: {v['por_etiqueta']}")
    for nombre, m in res["detectores"].items():
        (tn, fp), (fn, tp) = m["matriz_confusion"]["valores"]
        print(f"{nombre:<9} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
              f"| TN={tn} FP={fp} FN={fn} TP={tp} | alerta por etiqueta: "
              f"{m['tasa_alerta_por_etiqueta_pct']}")
    print("=" * 60)
    print(f"Archivos en {SALIDA}: metricas_test.json, errores_test.csv, "
          "matriz_confusion.png, report.md (sección Test)")


if __name__ == "__main__":
    main()
