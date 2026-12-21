"""Constantes del proyecto: rutas, cortes temporales y supuestos de negocio."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("VN2_DATA", ROOT / "data" / "raw" / "vn2"))

ID_COLS = ["Store", "Product"]
HIERARCHY = ["ProductGroup", "Division", "Department", "DepartmentGroup", "StoreFormat", "Format"]

# Cortes temporales (lunes de cada semana)
FIRST_WEEK = pd.Timestamp("2021-04-12")
TRAIN_END = pd.Timestamp("2022-12-26")       # último lunes del entrenamiento inicial
STREAM_START = pd.Timestamp("2023-01-02")    # primer lote en producción
STREAM_END = pd.Timestamp("2024-04-08")      # último lunes de los 17 lotes
OFFICIAL_START = pd.Timestamp("2024-04-15")  # rondas oficiales de VN2 (opcional)

# Previsión y reposición
HORIZON = 3          # semanas que cubre cada pedido: 2 de plazo + 1 hasta el siguiente pedido
LEAD_TIME = 2        # semanas desde que se pide hasta que llega
MIN_LAG = HORIZON    # ninguna variable puede usar ventas más recientes que t-3
BATCH_WEEKS = 4      # semanas por lote

# Costes de VN2, usados como supuestos de negocio
SHORTAGE_COST = 1.0  # € por unidad de venta perdida
HOLDING_COST = 0.2   # € por unidad en estantería al final de la semana
# Ratio crítico de un periodo, b / (b + h) ≈ 0,833. Solo como referencia: es el percentil con el que se
# entrenaron las versiones publicadas (v1-v10, docs/export/v1_p0833/), y no el que se usa ahora.
CRITICAL_RATIO = SHORTAGE_COST / (SHORTAGE_COST + HOLDING_COST)
# Percentil del modelo cuantílico (quantile_alpha de XGBoost): el nivel objetivo S_k es este percentil de
# la demanda de las semanas k, k+1 y k+2. Origen: elegido por coste en la validación de 2022 (las 12
# semanas del 10-10-2022 al 26-12-2022, rejilla 0,60-0,85), media de 10 semillas, híbrido de retardo 3
# (las variables de producción); cuaderno 05, secciones 7.3 y 9. Está por debajo de 0,833 porque una unidad
# que sobra paga almacenaje unas 2 semanas, no una (cuaderno 05, sección 7.4).
QUANTILE_ALPHA = 0.65

# Servicios (en el Mac; dentro de Docker se sobrescriben por variables de entorno)
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001")
MONITORING_DB_URI = os.environ.get(
    "MONITORING_DB_URI", "postgresql+psycopg2://monitoring:monitoring@localhost:5432/monitoring")
MONITORING_EXPERIMENT = os.environ.get("MONITORING_EXPERIMENT", "vn2-monitoring")

# Reglas de decisión (umbrales iniciales; se calibran con los resultados)
WAPE_MAX_RATIO = 1.10      # WAPE del lote / WAPE de referencia del champion
DRIFT_THRESHOLD = 0.10     # distancia de Jensen-Shannon por columna (Evidently, log natural)
DRIFT_MAX_SHARE = 0.30     # fracción de variables con drift que dispara el reentrenamiento
PROMOTION_MIN_GAIN = 0.01  # el challenger tiene que bajar el WAPE del champion al menos un 1 %
REF_WEEKS = 52             # referencia del drift: el último año del entrenamiento (todas las estaciones)
DUEL_WEEKS = 2             # semanas finales del lote reservadas para el duelo champion/challenger
