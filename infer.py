"""Inferencia por ventana de 20 s sobre el CSV de sensores.

--input <csv>     modo en vivo, sobre el CSV que escribe la Raspi.
--replay <csv>    recorre un CSV ya grabado como si llegara en vivo (solo para probar).

No importa matplotlib: en la Raspi bastan pandas, numpy, scikit-learn y joblib.
"""
import argparse
import csv
import io
import json
import os
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from features import MIN_FILAS, cargar_csv, construir_ventanas, limpiar, puntuar

RAIZ = Path(__file__).parent
SALIDA = RAIZ / "outputs"
PREDICCIONES = SALIDA / "predicciones.csv"
COLUMNAS_SALIDA = ["ts_ventana", "score", "prediccion", "estado", "n_filas",
                   "dist_imputadas", "lecturas_invalidas", "version_modelo"]

LIMITE_ENLACE_S = 30  # sin filas nuevas en este tiempo -> ENLACE_CAIDO
BYTES_COLA = 64 * 1024  # ~1.400 filas (~45 min a 2 s/fila); sobra para una ventana
MARGEN_S = 1  # espera tras el cierre de la ventana para que se escriba la última fila


def cargar_modelo():
    if not (SALIDA / "modelo.joblib").exists():
        raise SystemExit("Falta outputs/modelo.joblib: corre python train.py o copia el artifact")
    modelo = joblib.load(SALIDA / "modelo.joblib")
    meta = json.loads((SALIDA / "meta.json").read_text(encoding="utf-8"))
    if meta["sklearn_version"] != sklearn.__version__:
        print(f"ADVERTENCIA: modelo entrenado con sklearn {meta['sklearn_version']}, "
              f"instalado {sklearn.__version__}")
    return modelo, meta


def leer_cola(path):
    """Lee el encabezado y las últimas filas completas del CSV, sin cargarlo entero."""
    with open(path, "rb") as f:
        encabezado = f.readline()
        tam = f.seek(0, os.SEEK_END)
        desde = max(len(encabezado), tam - BYTES_COLA)
        f.seek(desde)
        cola = f.read()
    if desde > len(encabezado):
        cola = cola.split(b"\n", 1)[1] if b"\n" in cola else b""  # primera línea, cortada
    cola = cola[:cola.rfind(b"\n") + 1]  # última línea, quizás a medio escribir
    return cargar_csv(io.StringIO((encabezado + cola).decode("utf-8", errors="replace")))


def clasificar(ts, ventana, enlace_caido, modelo, meta):
    """`ventana` es un DataFrame de una fila (salida de construir_ventanas) o None."""
    fila = {"ts_ventana": ts, "score": "", "prediccion": "", "estado": "OK",
            "n_filas": 0, "dist_imputadas": 0, "lecturas_invalidas": 0,
            "version_modelo": meta["version_modelo"]}
    if ventana is not None:
        v = ventana.iloc[0]
        fila.update(n_filas=int(v["n_filas"]), dist_imputadas=int(v["dist_imputadas"]),
                    lecturas_invalidas=int(v["lecturas_invalidas"]))

    if enlace_caido:
        fila["estado"] = "ENLACE_CAIDO"
    elif fila["n_filas"] < MIN_FILAS:
        fila["estado"] = "SIN_DATOS"
    else:
        score = float(puntuar(modelo, ventana)[0])
        fila["score"] = round(score, 5)
        fila["prediccion"] = "anomalo" if score > meta["umbral"] else "normal"
    return fila


def registrar(fila, umbral):
    texto = f"{fila['ts_ventana']} | {fila['estado']:<12} | n={fila['n_filas']:<3}"
    if fila["estado"] == "OK":
        texto += f" | {fila['prediccion']:<8} | score {fila['score']:+.3f} (umbral {umbral:+.3f})"
    if fila["dist_imputadas"]:
        texto += f" | dist imputadas: {fila['dist_imputadas']}"
    if fila["lecturas_invalidas"]:
        texto += f" | [!] lecturas inválidas: {fila['lecturas_invalidas']}"
    print(texto, flush=True)

    nuevo = not PREDICCIONES.exists()
    with open(PREDICCIONES, "a", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS_SALIDA)
        if nuevo:
            escritor.writeheader()
        escritor.writerow(fila)


def en_vivo(path, modelo, meta):
    ventana_s = meta["ventana_s"]
    while True:
        ahora = time.time()
        cierre = int(ahora // ventana_s + 1) * ventana_s
        time.sleep(cierre + MARGEN_S - ahora)
        # Hora local, igual que los timestamps que escribe la Raspi
        ts = pd.Timestamp.fromtimestamp(cierre - ventana_s)

        enlace_caido = not path.exists() or time.time() - path.stat().st_mtime > LIMITE_ENLACE_S
        ventana = None
        if not enlace_caido:
            try:
                df, _ = limpiar(leer_cola(path))
                ventanas = construir_ventanas(df, ventana_s)
                ventana = ventanas[ventanas["ts_ventana"] == ts]
                ventana = ventana if len(ventana) else None
            except (ValueError, pd.errors.ParserError) as e:
                print(f"[!] no se pudo leer {path.name}: {e}")
        registrar(clasificar(ts, ventana, enlace_caido, modelo, meta), meta["umbral"])


def replay(path, velocidad, desde, max_ventanas, modelo, meta):
    ventana_s = meta["ventana_s"]
    df, _ = limpiar(cargar_csv(path))
    ventanas = construir_ventanas(df, ventana_s).set_index("ts_ventana", drop=False)

    inicio = pd.Timestamp(desde) if desde else df["timestamp"].iloc[0]
    inicios = pd.date_range(inicio.floor(f"{ventana_s}s"), df["timestamp"].iloc[-1],
                            freq=f"{ventana_s}s")
    if max_ventanas:
        inicios = inicios[:max_ventanas]

    for ts in inicios:
        cierre = ts + pd.Timedelta(seconds=ventana_s)
        # Última fila "escrita" antes del cierre (equivale al mtime del modo en vivo)
        i = df["timestamp"].searchsorted(cierre, side="left") - 1
        enlace_caido = i < 0 or (cierre - df["timestamp"].iloc[i]).total_seconds() > LIMITE_ENLACE_S
        ventana = ventanas.loc[[ts]] if ts in ventanas.index else None
        registrar(clasificar(ts, ventana, enlace_caido, modelo, meta), meta["umbral"])
        time.sleep(ventana_s / velocidad)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--input", type=Path, help="CSV en vivo que escribe la Raspi")
    modo.add_argument("--replay", type=Path, help="CSV grabado para simular el modo en vivo")
    parser.add_argument("--velocidad", type=float, default=1.0,
                        help="replay: factor de aceleración (1 = tiempo real)")
    parser.add_argument("--desde", help="replay: hora de inicio, ej. 2026-10-21T10:00")
    parser.add_argument("--max-ventanas", type=int, help="replay: cuántas ventanas recorrer")
    args = parser.parse_args()
    if args.velocidad <= 0:
        parser.error("--velocidad debe ser > 0")

    modelo, meta = cargar_modelo()
    SALIDA.mkdir(exist_ok=True)
    print(f"Modelo {meta['version_modelo']} | umbral {meta['umbral']:.5f} | "
          f"ventana {meta['ventana_s']} s | registrando en {PREDICCIONES}")
    try:
        if args.input:
            en_vivo(args.input, modelo, meta)
        else:
            replay(args.replay, args.velocidad, args.desde, args.max_ventanas, modelo, meta)
    except KeyboardInterrupt:
        print("Detenido.")


if __name__ == "__main__":
    main()
