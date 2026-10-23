"""Guía los ensayos etiquetados (Parte C) y escribe la bitácora sola.

Se corre en el MISMO equipo que está guardando el CSV de sensores, con ese
programa ya corriendo, para que la hora de la bitácora y la del CSV salgan del
mismo reloj:

    python3 ensayos.py --csv <csv_de_sensores> --sesion S1

Solo usa la biblioteca estándar de Python: no hay que instalar nada.
Si se corta (Ctrl+C), se vuelve a correr el mismo comando y sigue donde quedó.
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ENCABEZADO = ["timestamp", "temp_C", "hum_pct", "luz_lux", "dist_cm", "bpm", "movimiento"]
COLUMNAS_BITACORA = ["sesion", "inicio", "fin", "etiqueta", "descripcion", "responsable"]
FORMATO_HORA = "%Y-%m-%d %H:%M:%S"

# Duraciones con 30 s de margen: aunque se pierda la ventana del borde, el plan
# completo junta al menos 108 ventanas de 20 s.
ESCENARIOS = {
    "sin_actividad": {
        "duracion_s": 210,
        "preparacion_s": 60,
        "instruccion": "Sal de la sala ANTES de que empiece y no entres hasta que termine.\n"
                       "Deja la luz como está (no prendas ni apagues nada).",
        "descripcion": "sala vacia luz fija",
    },
    "movimiento": {
        "duracion_s": 150,
        "preparacion_s": 20,
        "instruccion": "Camina de un lado a otro frente al sensor de movimiento (PIR),\n"
                       "a entre 1 y 3 metros, durante todo el ensayo.",
        "descripcion": "caminar frente al PIR a 1-3 m",
    },
    "presencia_cercana": {
        "duracion_s": 150,
        "preparacion_s": 20,
        "instruccion": "Quédate quieto (o deja una caja) a MENOS de 1 metro frente al\n"
                       "sensor de distancia (ultrasónico). No te muevas.",
        "descripcion": "persona u objeto quieto a menos de 1 m",
    },
}

# Cada escenario repartido entre las dos sesiones: 6 vacío, 5 movimiento, 4 presencia
PLAN = {
    "S1": ["sin_actividad", "movimiento", "presencia_cercana", "sin_actividad",
           "movimiento", "presencia_cercana", "sin_actividad", "movimiento"],
    "S2": ["sin_actividad", "movimiento", "presencia_cercana", "sin_actividad",
           "presencia_cercana", "sin_actividad", "movimiento"],
}

SEGUNDOS_POR_FILA = 2  # el CSV de sensores trae una fila cada ~2 s
MAX_RETRASO_S = 15  # si la última fila es más vieja, el CSV no se está escribiendo
BYTES_COLA = 64 * 1024


def salir(mensaje):
    print(f"\nERROR: {mensaje}")
    sys.exit(1)


def leer_cola(ruta):
    """Devuelve (encabezado, horas de las últimas filas) sin leer el CSV entero."""
    with open(ruta, "rb") as f:
        encabezado = f.readline()
        tam = f.seek(0, os.SEEK_END)
        desde = max(len(encabezado), tam - BYTES_COLA)
        f.seek(desde)
        cola = f.read()
    if desde > len(encabezado):
        cola = cola.split(b"\n", 1)[1] if b"\n" in cola else b""  # primera línea, cortada
    horas = []
    for linea in cola.decode("utf-8", "replace").splitlines():
        try:
            horas.append(datetime.fromisoformat(linea.split(",", 1)[0].strip()))
        except ValueError:
            pass  # línea a medio escribir o basura del puerto serial
    return encabezado.decode("utf-8", "replace").strip().split(","), horas


def revisar_csv(ruta):
    if not ruta.exists():
        salir(f"No existe {ruta}. Revisa la ruta del CSV de sensores.")
    encabezado, horas = leer_cola(ruta)
    if encabezado != ENCABEZADO:
        salir("El CSV de sensores no tiene el formato esperado.\n"
              f"  Tiene:    {','.join(encabezado)}\n"
              f"  Esperado: {','.join(ENCABEZADO)}")
    if not horas:
        salir("El CSV no tiene filas. ¿Está corriendo el programa que guarda los sensores?")
    ultima = max(horas)
    ahora = datetime.now()
    if abs((ahora - ultima).total_seconds()) > MAX_RETRASO_S:
        salir(f"La última fila del CSV es del {ultima:%d-%m %H:%M:%S} y este equipo marca el "
              f"{ahora:%d-%m %H:%M:%S}.\nO el programa que guarda los sensores está detenido, o "
              "este script no está corriendo en el mismo equipo que guarda el CSV.")


def contar_filas(ruta, inicio, fin):
    _, horas = leer_cola(ruta)
    return sum(inicio <= h < fin for h in horas)


def proximo_minuto(desde):
    return (desde + timedelta(minutes=1)).replace(second=0, microsecond=0)


def esperar_hasta(momento, texto):
    while True:
        falta = (momento - datetime.now()).total_seconds()
        if falta <= 0:
            break
        m, s = divmod(int(falta + 0.999), 60)
        print(f"\r  {texto} {m:02d}:{s:02d} ", end="", flush=True)
        time.sleep(min(1, falta))
    print(f"\r  {texto} 00:00 ")


def ensayos_hechos(bitacora, sesion):
    if not bitacora.exists():
        return 0
    with open(bitacora, newline="", encoding="utf-8") as f:
        return sum(fila["sesion"] == sesion for fila in csv.DictReader(f))


def anotar(bitacora, fila):
    nuevo = not bitacora.exists()
    with open(bitacora, "a", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(COLUMNAS_BITACORA)
        escritor.writerow(fila)


def hacer_ensayo(n, total, etiqueta, args, bitacora):
    esc = ESCENARIOS[etiqueta]
    m, s = divmod(esc["duracion_s"], 60)
    while True:
        print(f"\n=== Ensayo {n} de {total}: {etiqueta.upper()} ({m} min {s:02d} s) ===")
        print(esc["instruccion"])
        input("Presiona Enter cuando estés listo... ")
        revisar_csv(args.csv)

        inicio = proximo_minuto(datetime.now() + timedelta(seconds=esc["preparacion_s"]))
        fin = inicio + timedelta(seconds=esc["duracion_s"])
        print(f"Empieza a las {inicio:%H:%M:%S} y termina a las {fin:%H:%M:%S} "
              "(hora de este equipo).")
        esperar_hasta(inicio, "Empieza en")
        print("\a>>> EMPEZÓ")
        esperar_hasta(fin, "Termina en")
        print("\a>>> TERMINÓ")
        time.sleep(3)  # que alcancen a guardarse las últimas filas

        filas = contar_filas(args.csv, inicio, fin)
        esperadas = esc["duracion_s"] // SEGUNDOS_POR_FILA
        print(f"Se guardaron {filas} filas de sensores (lo normal es ~{esperadas}).")
        if filas < 0.8 * esperadas:
            print("OJO: faltan filas. Revisa que el Arduino siga conectado y repite el ensayo.")
        if input("Enter = guardar este ensayo / r + Enter = repetirlo: ").strip().lower() != "r":
            anotar(bitacora, [args.sesion, inicio.strftime(FORMATO_HORA), fin.strftime(FORMATO_HORA),
                              etiqueta, esc["descripcion"], args.responsable])
            print("Anotado en la bitácora.")
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, required=True,
                        help="CSV que está guardando el programa de los sensores")
    parser.add_argument("--sesion", required=True, choices=sorted(PLAN))
    parser.add_argument("--responsable", help="nombre de quien hace los ensayos (si falta, se pregunta)")
    parser.add_argument("--bitacora", type=Path,
                        help="por defecto, bitacora_ensayos.csv en la carpeta del CSV de sensores")
    args = parser.parse_args()
    bitacora = args.bitacora or args.csv.parent / "bitacora_ensayos.csv"

    plan = PLAN[args.sesion]
    hechos = ensayos_hechos(bitacora, args.sesion)
    if hechos >= len(plan):
        print(f"La sesión {args.sesion} ya está completa en {bitacora}.")
        return
    print(f"Sesión {args.sesion}: {len(plan)} ensayos, {hechos} ya hechos. Bitácora: {bitacora}")
    revisar_csv(args.csv)
    while not args.responsable:
        args.responsable = input("Tu nombre (queda anotado en la bitácora): ").strip().replace(",", " ")

    try:
        for n, etiqueta in enumerate(plan[hechos:], start=hechos + 1):
            hacer_ensayo(n, len(plan), etiqueta, args, bitacora)
    except KeyboardInterrupt:
        print("\n\nEnsayo cancelado: ese ensayo no se anotó. "
              "Corre el mismo comando para seguir donde quedaste.")
        return

    print(f"\nSesión {args.sesion} lista. Mándale a Emilio estos archivos:\n"
          f"  {args.csv.resolve()}\n  {bitacora.resolve()}")


if __name__ == "__main__":
    main()
