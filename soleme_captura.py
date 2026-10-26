"""
Laboratorio Integracion Arduino - Raspberry Pi

Script principal de adquisicion continua,
persistencia en CSV y tolerancia a fallas.

Arduino transmite:

temperatura,humedad,lux,distancia,bpm,movimiento

Ejemplo:

23.40,51.80,345.5,42.60,78,1

CSV generado:

timestamp,temp_C,hum_pct,luz_lux,dist_cm,bpm,movimiento
"""

import sys
import os
import glob
import time
import csv
import logging
import serial

from datetime import datetime


# ============================================================
# CONFIGURACION GENERAL
# ============================================================

GRUPO = "grupo_1"

BAUD_RATE = 9600

TIMEOUT_LECTURA = 3

INTERVALO_RECONEXION = 2


# ============================================================
# NOMBRES DE ARCHIVOS
# ============================================================

def obtener_nombres_archivos():

    fecha_str = datetime.now().strftime("%Y%m%d")

    nombre_csv = f"{GRUPO}_{fecha_str}_sensores.csv"

    nombre_log = f"{GRUPO}_{fecha_str}_eventos.log"

    return nombre_csv, nombre_log


# ============================================================
# LOGGER
# ============================================================

def configurar_logger(ruta_log):

    logger = logging.getLogger("AdquisicionLogger")

    logger.setLevel(logging.INFO)

    logger.handlers.clear()

    formato = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        "%Y-%m-%d %H:%M:%S"
    )


    # Archivo de log

    fh = logging.FileHandler(
        ruta_log,
        mode="a",
        encoding="utf-8"
    )

    fh.setFormatter(formato)

    logger.addHandler(fh)


    # Consola

    ch = logging.StreamHandler(sys.stdout)

    ch.setFormatter(formato)

    logger.addHandler(ch)

    return logger


# ============================================================
# BUSQUEDA DEL ARDUINO
# ============================================================

def buscar_puerto():

    puertos = (
        glob.glob("/dev/ttyACM*")
        +
        glob.glob("/dev/ttyUSB*")
    )

    return puertos[0] if puertos else None


# ============================================================
# MAIN
# ============================================================

def main():

    nombre_csv, nombre_log = obtener_nombres_archivos()

    logger = configurar_logger(nombre_log)


    logger.info(
        "=== INICIO DEL SISTEMA DE ADQUISICION ==="
    )

    logger.info(
        f"Archivo de datos: {nombre_csv}"
    )

    logger.info(
        f"Archivo de logs: {nombre_log}"
    )


    # ========================================================
    # CREACION / VERIFICACION CSV
    # ========================================================

    es_nuevo = (
        not os.path.exists(nombre_csv)
        or
        os.path.getsize(nombre_csv) == 0
    )


    with open(
        nombre_csv,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        if es_nuevo:

            writer.writerow([
                "timestamp",
                "temp_C",
                "hum_pct",
                "luz_lux",
                "dist_cm",
                "bpm",
                "movimiento"
            ])

            f.flush()

            logger.info(
                "Cabecera CSV escrita: "
                "[timestamp,temp_C,hum_pct,"
                "luz_lux,dist_cm,bpm,movimiento]"
            )


    ser = None

    ultimo_puerto = None


    try:

        while True:


            # =================================================
            # 1. CONEXION / RECONEXION SERIAL
            # =================================================

            while ser is None:

                puerto = buscar_puerto()


                if puerto is None:

                    time.sleep(
                        INTERVALO_RECONEXION
                    )

                    continue


                try:

                    logger.info(
                        f"Intentando abrir conexion "
                        f"con {puerto} "
                        f"a {BAUD_RATE} bps..."
                    )


                    ser = serial.Serial(
                        puerto,
                        BAUD_RATE,
                        timeout=TIMEOUT_LECTURA
                    )


                    # El Arduino UNO normalmente se reinicia
                    # al abrir el puerto serial.

                    time.sleep(2)


                    ser.reset_input_buffer()


                    ultimo_puerto = puerto


                    logger.info(
                        f"CONEXION ESTABLECIDA "
                        f"con {puerto}"
                    )


                except Exception as e:

                    logger.warning(
                        f"Fallo al abrir {puerto}: "
                        f"{e}. Reintentando..."
                    )

                    ser = None

                    time.sleep(
                        INTERVALO_RECONEXION
                    )


            # =================================================
            # 2. LECTURA SERIAL
            # =================================================

            try:

                raw_bytes = ser.readline()


                if not raw_bytes:

                    continue


                linea = raw_bytes.decode(
                    "utf-8",
                    errors="ignore"
                ).strip()


                if not linea:

                    continue


                # =============================================
                # SEPARAR CAMPOS
                # =============================================

                campos = linea.split(",")


                if len(campos) != 6:

                    logger.warning(
                        "Trama descartada "
                        f"(campos != 6): '{linea}'"
                    )

                    continue


                # =============================================
                # CONVERSION NUMERICA
                # =============================================

                try:

                    temperatura = float(
                        campos[0]
                    )

                    humedad = float(
                        campos[1]
                    )

                    luz = float(
                        campos[2]
                    )

                    distancia = float(
                        campos[3]
                    )

                    bpm = int(
                        campos[4]
                    )

                    movimiento = int(
                        campos[5]
                    )


                except ValueError:

                    logger.warning(
                        "Error de conversion numerica "
                        f"en trama: '{linea}'"
                    )

                    continue


                # =============================================
                # TIMESTAMP
                # =============================================

                timestamp_iso = (
                    datetime.now().isoformat(
                        timespec="seconds"
                    )
                )


                # =============================================
                # GUARDADO CSV
                # =============================================

                with open(
                    nombre_csv,
                    "a",
                    newline="",
                    encoding="utf-8"
                ) as f:

                    writer = csv.writer(f)

                    writer.writerow([
                        timestamp_iso,
                        temperatura,
                        humedad,
                        luz,
                        distancia,
                        bpm,
                        movimiento
                    ])

                    f.flush()


                # =============================================
                # LOG
                # =============================================

                logger.info(

                    f"Dato guardado | "
                    f"{timestamp_iso} | "
                    f"T: {temperatura:.2f} C | "
                    f"H: {humedad:.2f}% | "
                    f"Luz: {luz:.1f} lux | "
                    f"D: {distancia:.2f} cm | "
                    f"BPM: {bpm} | "
                    f"Mov: {movimiento}"
                )


            # =================================================
            # DESCONEXION USB
            # =================================================

            except (
                serial.SerialException,
                OSError
            ) as e:


                logger.error(
                    "DESCONEXION DETECTADA "
                    f"en {ultimo_puerto}: {e}"
                )


                logger.info(
                    "Iniciando modo de recuperacion... "
                    "esperando reconexion de Arduino"
                )


                try:

                    if ser:

                        ser.close()

                except Exception:

                    pass


                ser = None


                time.sleep(
                    INTERVALO_RECONEXION
                )


    # ========================================================
    # CTRL + C
    # ========================================================

    except KeyboardInterrupt:

        logger.info(
            "Detencion solicitada "
            "por el usuario (Ctrl + C)."
        )


    finally:

        if ser and ser.is_open:

            ser.close()


        logger.info(
            "=== SISTEMA DE ADQUISICION "
            "DETENIDO CON EXITO ==="
        )


# ============================================================
# EJECUCION
# ============================================================

if __name__ == "__main__":

    main()
