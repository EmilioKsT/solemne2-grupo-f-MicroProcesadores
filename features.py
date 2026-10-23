"""Carga, limpieza y ventaneo de las lecturas de sensores (Grupo F).

train.py, evaluate.py e infer.py usan estas mismas funciones, así que las
features son idénticas en entrenamiento, test e inferencia en la Raspi.
"""
import numpy as np
import pandas as pd

COLUMNAS = ["timestamp", "temp_C", "hum_pct", "luz_lux", "dist_cm", "bpm", "movimiento"]

# Rangos físicamente plausibles; fuera de ellos la lectura se marca como inválida
TEMP_RANGO = (-20, 60)
HUM_RANGO = (5, 95)

DIST_TIMEOUT = -1  # el ultrasónico entrega -1 cuando no recibe eco

# Ventanas con menos filas quedan como "sin datos" y no se predicen
MIN_FILAS = 5

# Columnas que entran al modelo (todas las de la ventana menos ts_ventana,
# n_filas y lecturas_invalidas)
FEATURES = [
    "pir_activaciones",
    "dist_media",
    "dist_min",
    "dist_std",
    "dist_imputadas",
    "lux_media",
    "lux_rango",
    "temp_tendencia",
    "hum_tendencia",
]


def cargar_csv(path):
    """Lee un CSV con el formato del crudo, parsea timestamp y ordena por tiempo.

    `path` puede ser una ruta o un objeto tipo archivo (infer.py le pasa la cola
    del CSV en vivo).
    """
    df = pd.read_csv(path)
    faltan = [c for c in COLUMNAS if c not in df.columns]
    if faltan:
        raise ValueError(
            f"{path}: faltan las columnas {faltan}. Se esperaban: {', '.join(COLUMNAS)}"
        )
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def limpiar(df):
    """Limpia sin borrar filas (borrar rompe la temporalidad). Devuelve (df, resumen)."""
    # bpm se descarta: el sensor de pulso solo mide con un dedo encima. En el
    # recinto entrega 0 (25 % de las filas) o valores > 180 (63 %), que es ruido
    # del sensor y no dice nada del estado del recinto.
    df = df.drop(columns=["bpm"])

    imputar = df["dist_cm"].eq(DIST_TIMEOUT) | df["dist_cm"].isna()
    df["dist_imputada"] = imputar
    df["dist_cm"] = (
        df["dist_cm"].mask(imputar).interpolate(method="linear", limit_direction="both")
    )

    df["lectura_invalida"] = (
        ~df["temp_C"].between(*TEMP_RANGO)
        | ~df["hum_pct"].between(*HUM_RANGO)
        | (df["luz_lux"] < 0)
    )

    resumen = {
        "filas": len(df),
        "dist_imputadas": int(imputar.sum()),
        "lecturas_invalidas": int(df["lectura_invalida"].sum()),
    }
    return df, resumen


def construir_ventanas(df, ventana_s=20):
    """Agrupa en ventanas fijas de `ventana_s` segundos alineadas al reloj.

    Devuelve una fila por ventana con al menos una lectura. Las ventanas con
    n_filas < MIN_FILAS se devuelven igual; el llamador decide qué hacer con ellas.
    """
    grupos = df.groupby(pd.Grouper(key="timestamp", freq=f"{ventana_s}s", origin="epoch"))
    v = grupos.agg(
        n_filas=("dist_cm", "size"),
        pir_activaciones=("movimiento", "sum"),
        dist_media=("dist_cm", "mean"),
        dist_min=("dist_cm", "min"),
        dist_std=("dist_cm", "std"),
        dist_imputadas=("dist_imputada", "sum"),
        lux_media=("luz_lux", "mean"),
        lux_max=("luz_lux", "max"),
        lux_min=("luz_lux", "min"),
        temp_primero=("temp_C", "first"),
        temp_ultimo=("temp_C", "last"),
        hum_primero=("hum_pct", "first"),
        hum_ultimo=("hum_pct", "last"),
        lecturas_invalidas=("lectura_invalida", "sum"),
    )
    v = v[v["n_filas"] > 0].copy()

    v["lux_rango"] = v["lux_max"] - v["lux_min"]
    v["temp_tendencia"] = v["temp_ultimo"] - v["temp_primero"]
    v["hum_tendencia"] = v["hum_ultimo"] - v["hum_primero"]
    for col in ["n_filas", "pir_activaciones", "dist_imputadas", "lecturas_invalidas"]:
        v[col] = v[col].astype(int)

    v = v.rename_axis("ts_ventana").reset_index()
    return v[["ts_ventana", "n_filas", *FEATURES, "lecturas_invalidas"]]


def puntuar(modelo, ventanas):
    """Score de anomalía: mayor = más anómalo."""
    return -modelo.decision_function(ventanas[FEATURES])
