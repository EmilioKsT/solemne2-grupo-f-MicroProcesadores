"""Entrena el detector de anomalías multivariable (IsolationForest) del Grupo F.

Split cronológico: train = días antes de INICIO_VALIDACION, validación = desde
INICIO_VALIDACION. Los ensayos de data/ensayos/ no se usan aquí (son el test).
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from features import FEATURES, MIN_FILAS, cargar_csv, construir_ventanas, limpiar, puntuar

# --- Parámetros (se cambian en la demo de PR) ---
VENTANA_S = 20
PERCENTIL_UMBRAL = 95
N_ESTIMATORS = 200
RANDOM_STATE = 42
INICIO_VALIDACION = "2026-10-21"

RAIZ = Path(__file__).parent
DATOS = RAIZ / "data" / "grupo_1_20261018_sensores.csv"
SALIDA = RAIZ / "outputs"
FRANJAS = [(0, 6), (6, 12), (12, 18), (18, 24)]

# Colores de la paleta de referencia (skill dataviz)
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
TINTA_MUTED = "#898781"
GRILLA = "#e1e0d9"
SERIE_1 = "#2a78d6"
SERIE_2 = "#eb6834"
ZONA_VAL = "#f0efec"


def pct(mascara):
    return round(100 * float(mascara.mean()), 2) if len(mascara) else None


def metricas_validacion(val, marcadas):
    horas = val["ts_ventana"].dt.hour
    franjas = []
    for desde, hasta in FRANJAS:
        en_franja = (horas >= desde) & (horas < hasta)
        franjas.append({
            "franja": f"{desde:02d}-{hasta:02d} h",
            "ventanas": int(en_franja.sum()),
            "marcadas": int(marcadas[en_franja].sum()),
            "pct_marcadas": pct(marcadas[en_franja]),
        })

    con_pir = val["pir_activaciones"] > 0
    coherencia = {
        "nota": "chequeo de coherencia, no métrica de evaluación",
        "pir_mayor_0": {"ventanas": int(con_pir.sum()), "pct_marcadas": pct(marcadas[con_pir])},
        "pir_igual_0": {"ventanas": int((~con_pir).sum()), "pct_marcadas": pct(marcadas[~con_pir])},
    }
    return {
        "ventanas": len(val),
        "marcadas": int(marcadas.sum()),
        "pct_marcadas": pct(marcadas),
        "por_franja": franjas,
        "coherencia_pir": coherencia,
    }


def fmt_pct(valor):
    return "-" if valor is None else f"{valor:.2f} %"


def imprimir(meta, val_m):
    print("=" * 60)
    print("Detector de anomalías Grupo F - IsolationForest")
    print("=" * 60)
    print(f"Ventana: {meta['ventana_s']} s | n_estimators: {meta['n_estimators']} | "
          f"percentil umbral: {meta['percentil_umbral']}")
    print(f"Filas crudas: {meta['limpieza']['filas']} | dist imputadas: "
          f"{meta['limpieza']['dist_imputadas']} | lecturas inválidas: "
          f"{meta['limpieza']['lecturas_invalidas']}")
    print(f"Ventanas sin datos (n_filas < {MIN_FILAS}), descartadas: {meta['ventanas_sin_datos']}")
    for nombre in ["train", "validacion"]:
        t = meta[nombre]
        print(f"{nombre:<11}: {t['desde']} a {t['hasta']} ({t['ventanas']} ventanas)")
    print(f"Umbral (p{meta['percentil_umbral']} de scores de train): {meta['umbral']:.5f}")
    print(f"Marcadas en train: {fmt_pct(meta['train']['pct_marcadas'])}")
    print("-" * 60)
    print(f"VALIDACIÓN: {val_m['marcadas']} de {val_m['ventanas']} ventanas marcadas "
          f"({fmt_pct(val_m['pct_marcadas'])})")
    print(f"{'Franja':<10}{'Ventanas':>10}{'Marcadas':>10}{'%':>10}")
    for f in val_m["por_franja"]:
        print(f"{f['franja']:<10}{f['ventanas']:>10}{f['marcadas']:>10}{fmt_pct(f['pct_marcadas']):>10}")
    c = val_m["coherencia_pir"]
    print(f"Coherencia PIR ({c['nota']}):")
    print(f"  PIR > 0: {fmt_pct(c['pir_mayor_0']['pct_marcadas'])} de "
          f"{c['pir_mayor_0']['ventanas']} ventanas marcadas")
    print(f"  PIR = 0: {fmt_pct(c['pir_igual_0']['pct_marcadas'])} de "
          f"{c['pir_igual_0']['ventanas']} ventanas marcadas")
    print("=" * 60)


def graficar(ventanas, umbral, inicio_val, ruta):
    fig, ax = plt.subplots(figsize=(12, 4.5), facecolor=SUPERFICIE)
    ax.set_facecolor(SUPERFICIE)

    fin = ventanas["ts_ventana"].max()
    ax.axvspan(inicio_val, fin, color=ZONA_VAL, zorder=0)
    ax.plot(ventanas["ts_ventana"], ventanas["score"], color=SERIE_1, lw=0.8, zorder=2,
            label="score por ventana")
    sobre = ventanas[ventanas["score"] > umbral]
    ax.scatter(sobre["ts_ventana"], sobre["score"], s=9, color=SERIE_2, zorder=3,
               linewidths=0, label="sobre el umbral (anómala)")
    ax.axhline(umbral, color=TINTA, lw=1.2, ls="--", zorder=4)

    ax.annotate(f"umbral p{PERCENTIL_UMBRAL} = {umbral:.3f}", xy=(0, umbral),
                xycoords=("axes fraction", "data"), xytext=(4, 5),
                textcoords="offset points", ha="left", color=TINTA, fontsize=9)
    ax.text(inicio_val, 1, "  validación", transform=ax.get_xaxis_transform(),
            va="top", ha="left", color=TINTA_2, fontsize=9)
    ax.text(ventanas["ts_ventana"].min(), 1, "train", transform=ax.get_xaxis_transform(),
            va="top", ha="left", color=TINTA_2, fontsize=9)

    ax.set_title("Score de anomalía por ventana de 20 s (mayor = más anómalo)",
                 loc="left", color=TINTA, fontsize=11)
    ax.set_ylabel("score", color=TINTA_2)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m\n%H:%M"))
    ax.tick_params(colors=TINTA_MUTED, labelsize=8)
    ax.grid(axis="y", color=GRILLA, lw=0.6)
    for lado in ["top", "right", "left"]:
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncol=2, frameon=False,
              fontsize=9, labelcolor=TINTA_2)
    ax.set_xlim(ventanas["ts_ventana"].min(), fin)

    fig.tight_layout()
    fig.savefig(ruta, dpi=150, facecolor=SUPERFICIE)
    plt.close(fig)


def escribir_reporte(meta, val_m, ruta):
    c = val_m["coherencia_pir"]
    lineas = [
        "# Reporte de entrenamiento - Grupo F",
        "",
        f"Commit: `{meta['github_sha'] or 'local'}` · Entrenado: {meta['fecha_entrenamiento']}",
        "",
        "## Parámetros",
        "",
        "| Parámetro | Valor |",
        "|---|---|",
        f"| Modelo | IsolationForest (sklearn {meta['sklearn_version']}) |",
        f"| Ventana | {meta['ventana_s']} s |",
        f"| n_estimators | {meta['n_estimators']} |",
        f"| random_state | {meta['random_state']} |",
        f"| Percentil del umbral | {meta['percentil_umbral']} |",
        f"| Features | {', '.join(meta['features'])} |",
        "",
        "## Datos",
        "",
        "| Tramo | Desde | Hasta | Ventanas |",
        "|---|---|---|---|",
        f"| Train | {meta['train']['desde']} | {meta['train']['hasta']} | {meta['train']['ventanas']} |",
        f"| Validación | {meta['validacion']['desde']} | {meta['validacion']['hasta']} | {meta['validacion']['ventanas']} |",
        "",
        f"Filas crudas: {meta['limpieza']['filas']} · `dist_cm` imputadas: "
        f"{meta['limpieza']['dist_imputadas']} · lecturas inválidas: "
        f"{meta['limpieza']['lecturas_invalidas']} · ventanas sin datos descartadas: "
        f"{meta['ventanas_sin_datos']}",
        "",
        "## Umbral",
        "",
        f"**{meta['umbral']:.5f}** (p{meta['percentil_umbral']} de los scores de train; "
        f"marca el {fmt_pct(meta['train']['pct_marcadas'])} de train)",
        "",
        "## Validación",
        "",
        f"Ventanas marcadas: **{val_m['marcadas']} de {val_m['ventanas']} "
        f"({fmt_pct(val_m['pct_marcadas'])})**",
        "",
        "| Franja | Ventanas | Marcadas | % |",
        "|---|---|---|---|",
        *[f"| {f['franja']} | {f['ventanas']} | {f['marcadas']} | {fmt_pct(f['pct_marcadas'])} |"
          for f in val_m["por_franja"]],
        "",
        f"Coherencia PIR ({c['nota']}):",
        "",
        "| Ventanas | N | % marcadas |",
        "|---|---|---|",
        f"| PIR > 0 | {c['pir_mayor_0']['ventanas']} | {fmt_pct(c['pir_mayor_0']['pct_marcadas'])} |",
        f"| PIR = 0 | {c['pir_igual_0']['ventanas']} | {fmt_pct(c['pir_igual_0']['pct_marcadas'])} |",
        "",
    ]
    ruta.write_text("\n".join(lineas), encoding="utf-8")


def main():
    SALIDA.mkdir(exist_ok=True)

    df, resumen = limpiar(cargar_csv(DATOS))
    ventanas = construir_ventanas(df, VENTANA_S)
    sin_datos = ventanas["n_filas"] < MIN_FILAS
    ventanas = ventanas[~sin_datos].reset_index(drop=True)

    inicio_val = pd.Timestamp(INICIO_VALIDACION)
    es_val = ventanas["ts_ventana"] >= inicio_val
    train, val = ventanas[~es_val], ventanas[es_val]
    if train.empty or val.empty:
        raise SystemExit(f"Split vacío con INICIO_VALIDACION={INICIO_VALIDACION}")

    modelo = make_pipeline(
        SimpleImputer(strategy="median"),
        IsolationForest(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE),
    )
    modelo.fit(train[FEATURES])

    ventanas["score"] = puntuar(modelo, ventanas)
    score_train = ventanas.loc[~es_val, "score"]
    umbral = float(np.percentile(score_train, PERCENTIL_UMBRAL))
    marcadas_val = ventanas.loc[es_val, "score"] > umbral
    val_m = metricas_validacion(val, marcadas_val)

    sha = os.environ.get("GITHUB_SHA")
    ahora = datetime.now(timezone.utc)
    meta = {
        "version_modelo": sha[:7] if sha else ahora.strftime("local-%Y%m%d%H%M%S"),
        "features": FEATURES,
        "ventana_s": VENTANA_S,
        "min_filas": MIN_FILAS,
        "percentil_umbral": PERCENTIL_UMBRAL,
        "umbral": umbral,
        "n_estimators": N_ESTIMATORS,
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "train": {
            "desde": str(train["ts_ventana"].min()),
            "hasta": str(train["ts_ventana"].max()),
            "ventanas": len(train),
            "pct_marcadas": pct(score_train > umbral),
        },
        "validacion": {
            "desde": str(val["ts_ventana"].min()),
            "hasta": str(val["ts_ventana"].max()),
            "ventanas": len(val),
        },
        "ventanas_sin_datos": int(sin_datos.sum()),
        "limpieza": resumen,
        "fecha_entrenamiento": ahora.isoformat(timespec="seconds"),
        "github_sha": sha,
    }

    joblib.dump(modelo, SALIDA / "modelo.joblib")
    (SALIDA / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (SALIDA / "metricas_validacion.json").write_text(
        json.dumps(val_m, indent=2, ensure_ascii=False), encoding="utf-8")
    graficar(ventanas, umbral, inicio_val, SALIDA / "score_tiempo.png")
    escribir_reporte(meta, val_m, SALIDA / "report.md")

    imprimir(meta, val_m)
    print(f"Archivos en {SALIDA}: modelo.joblib, meta.json, metricas_validacion.json, "
          "score_tiempo.png, report.md")


if __name__ == "__main__":
    main()
