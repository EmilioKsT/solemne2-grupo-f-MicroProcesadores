# solemne2-grupo-f-MicroProcesadores

Detector de anomalías multivariable para el recinto monitoreado por el Grupo F
(Arduino Uno + sensores, Raspberry Pi). Toma las lecturas crudas de los sensores,
las agrupa en ventanas de 20 s, calcula features por ventana y las puntúa con un
`IsolationForest`. Una ventana es anómala si su score supera el percentil 95 de
los scores de entrenamiento.

El entrenamiento corre en GitHub Actions sobre un runner self-hosted, con reporte CML.

## Estructura

```
.github/workflows/cml.yaml          CI: entrena, evalúa, sube artifact y comenta con CML
data/grupo_1_20261018_sensores.csv  dataset crudo (no se edita)
data/ensayos/                       ensayos reales etiquetados para test (ver formato abajo)
features.py                         carga, limpieza y ventanas; compartido por los 3 scripts
train.py                            entrena el modelo, fija el umbral y valida
evaluate.py                         métricas de test sobre data/ensayos/, modelo vs baseline
infer.py                            inferencia por ventana: en vivo o replay
requirements.txt                    versiones exactas
outputs/                            todo lo generado (no se versiona)
```

## Dataset

`data/grupo_1_20261018_sensores.csv`: 151.457 filas, del 2026-10-18 00:04:30 al
2026-10-21 12:22:37. Una fila cada ~2 s (rango 1–3 s), sin huecos > 10 s, sin NaN.
No trae etiquetas.

| Columna | Unidad | Notas |
|---|---|---|
| `timestamp` | ISO 8601, hora local | |
| `temp_C` | °C | |
| `hum_pct` | % HR | |
| `luz_lux` | lux | 0 de noche, máx 6.745 |
| `dist_cm` | cm | ultrasónico; base ~195 cm (pared). `-1` = timeout (12 filas) |
| `bpm` | pulsaciones/min | **no se usa** |
| `movimiento` | 0/1 | PIR; 2,6 % de las filas en 1 |

- **`bpm`**: el sensor de pulso solo mide con un dedo encima. En el recinto entrega
  0 (25 % de las filas) o valores > 180 (63 %). Es ruido del sensor, así que se
  descarta.
- **`dist_cm == -1`**: no se borran filas, porque se perdería la temporalidad. El
  `-1` pasa a NaN y se interpola linealmente; la ventana registra cuántas
  distancias se imputaron (`dist_imputadas`).
- **Lecturas inválidas**: temperatura fuera de [−20, 60] °C, humedad fuera de
  [5, 95] % o lux < 0. Se marcan y se cuentan por ventana; no se borran. En este
  dataset hay 0.

## Ventana y features

Unidad de observación: **ventana fija de 20 s alineada al reloj** (empieza en
:00, :20 y :40 de cada minuto; ≈10 filas). Las ventanas con menos de 5 filas
quedan como "sin datos" y no se predicen.

| Feature | Cálculo |
|---|---|
| `pir_activaciones` | suma de `movimiento` |
| `dist_media`, `dist_min`, `dist_std` | sobre `dist_cm` |
| `dist_imputadas` | n° de `dist_cm` interpoladas |
| `lux_media` | media de `luz_lux` |
| `lux_rango` | máx − mín de `luz_lux` |
| `temp_tendencia`, `hum_tendencia` | último − primero |

Además se calculan `n_filas` y `lecturas_invalidas` (control, no entran al modelo).

## Decisiones

| Tema | Decisión |
|---|---|
| Modelo | `IsolationForest` (scikit-learn), detector de anomalías multivariable |
| Ventana | 20 s fijos, alineados al reloj (≈10 filas) |
| Train | 2026-10-18 al 2026-10-20 |
| Validación | 2026-10-21 (cronológico) |
| Test | ensayos reales con bitácora en `data/ensayos/` |
| Umbral | percentil 95 de los scores de **train** |
| Baseline | regla fija: anómalo si `pir_activaciones > 0` o `dist_min < 150` cm |
| Faltantes | no se borran filas; `dist_cm == -1` → NaN → interpolación lineal, contando las imputadas |
| Evaluación | `sin_actividad` = normal (0); `movimiento` y `presencia_cercana` = anómalo (1) |

Los ensayos de `data/ensayos/` nunca se usan para entrenar ni para ajustar el umbral.

## Correr local

Requiere Python ≥ 3.10.

```bash
python -m venv .venv
# Linux/Mac:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python train.py
python infer.py --replay data/grupo_1_20261018_sensores.csv --desde 2026-10-21T10:00 --max-ventanas 15 --velocidad 100
```

Los parámetros de entrenamiento están al inicio de `train.py` (`VENTANA_S`,
`PERCENTIL_UMBRAL`, `N_ESTIMATORS`, `RANDOM_STATE`, `INICIO_VALIDACION`).

### Salidas

| Script | Archivo en `outputs/` | Contenido |
|---|---|---|
| `train.py` | `modelo.joblib` | pipeline `SimpleImputer(median)` + `IsolationForest` |
| | `meta.json` | features, ventana, umbral, versión de sklearn, rangos de fechas, commit |
| | `metricas_validacion.json` | % marcado en validación, por franja horaria y chequeo de coherencia con el PIR |
| | `score_tiempo.png` | score vs tiempo, umbral y tramo de validación |
| | `report.md` | resumen en tablas (lo publica CML) |
| `evaluate.py` | `metricas_test.json` | matriz de confusión, precision, recall, F1 y tasa de alerta por etiqueta, modelo y baseline |
| | `errores_test.csv` | FP y FN con hora, sesión y etiqueta |
| | `matriz_confusion.png` | matrices de confusión, modelo y baseline |
| | `report.md` | agrega la sección "Test" |
| `infer.py` | `predicciones.csv` | una fila por ventana (se agrega al final) |

### Evaluación

```bash
python evaluate.py                       # usa data/ensayos/
python evaluate.py --ensayos-dir <carpeta>
```

Advierte si hay menos de 100 ventanas etiquetadas.

### Inferencia

```bash
python infer.py --input <csv_en_vivo>
python infer.py --replay <csv> --velocidad <x> [--desde <hora>] [--max-ventanas <n>]
```

Cada 20 s (alineado al reloj) toma la ventana recién cerrada y registra un estado:

| Estado | Cuándo |
|---|---|
| `OK` | se predice `normal` o `anomalo` |
| `SIN_DATOS` | la ventana tiene menos de 5 filas |
| `ENLACE_CAIDO` | el CSV no se modificó en los últimos 30 s (en replay: 30 s sin filas nuevas) |

Columnas de `predicciones.csv`: `ts_ventana, score, prediccion, estado, n_filas,
dist_imputadas, lecturas_invalidas, version_modelo`. En modo en vivo solo lee
los últimos 64 KB del CSV, así que no se pone más lento a medida que el archivo
crece. `--replay` es solo para probar.

### Raspberry Pi

La Raspi solo infiere y no necesita matplotlib:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install $(grep -v matplotlib requirements.txt)
# copiar modelo.joblib y meta.json del artifact a outputs/
python infer.py --input <csv_en_vivo>
```

scikit-learn tiene que ser la misma versión con la que se entrenó (`meta.json`).
Las versiones de `requirements.txt` tienen wheels para Python 3.11 en aarch64
(Raspberry Pi OS de 64 bits).

## CI (GitHub Actions + CML)

`.github/workflows/cml.yaml` corre en cada push a `main`, y también a mano desde
Actions → *Run workflow*:

1. Corre en el runner **self-hosted** (on-premise).
2. Prepara Python: en Windows/Mac, `setup-python` 3.11; en Linux, un venv con
   el `python3` del sistema (`setup-python` no trae binarios para todas las
   versiones de Ubuntu). Luego instala `requirements.txt`.
3. Ejecuta `python train.py`; las métricas de validación quedan en el log del paso *Train model*.
4. Si existe `data/ensayos/bitacora_ensayos.csv`, ejecuta `python evaluate.py`.
5. Sube `outputs/` como artifact `modelo-y-resultados`.
6. Publica `outputs/report.md` como comentario en el commit con
   `cml comment create`. Usa el secret `REPO_TOKEN` (PAT con scopes `repo` y
   `workflow`). Este paso no bloquea el job si falla.

Si no hay un runner conectado, el job queda en *Waiting for a runner*.

## Formato de `data/ensayos/`

- **Capturas**: uno o más CSV con el mismo formato que el crudo
  (`timestamp,temp_C,hum_pct,luz_lux,dist_cm,bpm,movimiento`). Cada archivo se
  limpia y se ventanea por separado.
- **Bitácora**: `bitacora_ensayos.csv`

  ```
  sesion,inicio,fin,etiqueta,descripcion,responsable
  S1,2026-11-05 10:01:00,2026-11-05 10:04:00,sin_actividad,recinto vacío luz fija,<nombre>
  S1,2026-11-05 10:05:00,2026-11-05 10:07:00,movimiento,caminar frente al PIR a 2 m,<nombre>
  ```

  - `inicio`/`fin` con el reloj del equipo que registra.
  - `etiqueta` ∈ {`sin_actividad`, `movimiento`, `presencia_cercana`}.
  - Los intervalos no se pueden solapar.

Una ventana toma la etiqueta solo si cae completa dentro de un intervalo. Las que
cruzan un borde o quedan fuera se excluyen, y el reporte dice cuántas fueron.
