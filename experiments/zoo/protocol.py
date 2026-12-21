"""Reglas comunes de la comparativa: qué se sabe al pedir y qué tiene que prever cada modelo.

Cómo se usa el nivel objetivo (ver src/retail/policy.py): en la semana t se pide
    pedido_t = máx(0, S_t − stock − pedidos en tránsito)
y el pedido llega al empezar t+2. El siguiente pedido llega en t+3, así que la posición de inventario
tras pedir tiene que cubrir la demanda de t, t+1 y t+2: S_t es el percentil 0,83 de y3_t = d_t + d_{t+1} + d_{t+2}.

Qué se sabe al pedir (reglas de VN2): las ventas hasta t-1. La comparación principal usa esa regla:
un modelo de series ve un contexto que acaba en t-1 y prevé los horizontes 1, 2 y 3 (t, t+1 y t+2).
El híbrido publicado usa variables con retardo ≥ 3 (ventas hasta t-3); `lag=3` queda como referencia
de lo publicado (contexto hasta t-3, horizontes 3, 4 y 5). Ningún modelo ve una semana posterior a t-lag.
"""
import numpy as np
import pandas as pd

from retail import backtest
from retail import config as C

CONTEXT_LAG = 1                  # regla de VN2: al pedir antes de la semana t se conocen las ventas hasta t-1
PUBLISHED_LAG = C.MIN_LAG        # el híbrido publicado: variables hasta t-3 (referencia)
QUANTILE = C.CRITICAL_RATIO      # 1 / (1 + 0,2) ≈ 0,833
# Resultados publicados (v1-v10, percentil 0,833), archivados antes de cambiar el percentil de producción:
# la reproducción al céntimo y las promociones publicadas se leen de aquí, no de docs/export/
PUBLISHED_DIR = C.ROOT / "docs" / "export" / "v1_p0833"


def horizons(lag: int = CONTEXT_LAG) -> tuple[int, ...]:
    """Horizontes que cubre S_t contados desde el final del contexto: (1, 2, 3) con t-1; (3, 4, 5) con t-3."""
    return tuple(range(lag, lag + C.HORIZON))


HORIZONS = horizons()


def context_end(order_week: pd.Timestamp, lag: int = CONTEXT_LAG) -> pd.Timestamp:
    """Última semana que puede ver un modelo al calcular S para la semana de pedido `order_week`."""
    return pd.Timestamp(order_week) - pd.Timedelta(weeks=lag)


def target_weeks(order_week: pd.Timestamp) -> list[pd.Timestamp]:
    """Semanas de demanda que cubre S_t: t, t+1 y t+2."""
    return [pd.Timestamp(order_week) + pd.Timedelta(weeks=k) for k in range(C.HORIZON)]


def stream_weeks() -> list[pd.Timestamp]:
    """Las 67 semanas de los 17 lotes de producción."""
    return list(pd.date_range(C.STREAM_START, C.STREAM_END, freq="7D"))


def validation_weeks() -> list[pd.Timestamp]:
    """Semanas de pedido de validación: las 3 ventanas de 4 semanas de backtest.py (oct-dic 2022).
    Toda decisión de método se toma aquí y se fija antes de mirar los lotes."""
    return [w for s, e in backtest.windows() for w in pd.date_range(s, e, freq="7D")]


def check_context(order_week: pd.Timestamp, last_seen: pd.Timestamp, lag: int = CONTEXT_LAG) -> None:
    """Falla si un modelo ha visto una semana posterior a t-lag."""
    if pd.Timestamp(last_seen) > context_end(order_week, lag):
        raise AssertionError(f"Fuga: para pedir en {pd.Timestamp(order_week).date()} se ha usado "
                             f"{pd.Timestamp(last_seen).date()} (máximo {context_end(order_week, lag).date()})")


def context_panel(fe: pd.DataFrame, order_week: pd.Timestamp, value: str = "demand_obs",
                  min_weeks: int = 1, lag: int = CONTEXT_LAG) -> pd.DataFrame:
    """Contexto de los modelos de series para pedir en `order_week`: series × semanas, de la primera
    venta de cada serie hasta t-lag incluido. Las semanas sin stock quedan como NaN (demanda desconocida),
    no como cero. Antes de la primera venta la serie no existe (NaN a la izquierda)."""
    end = context_end(order_week, lag)
    h = fe[fe["week"] <= end]
    m = h.pivot_table(index=["Store", "Product"], columns="week", values=value, aggfunc="first",
                      observed=True, dropna=False)
    m = m.loc[h.groupby(["Store", "Product"], observed=True).size().pipe(lambda s: s[s >= min_weeks]).index]
    check_context(order_week, m.columns.max(), lag)
    return m


# --------------------------------------------------------- cuantil de la demanda de 3 semanas
def quantile_of_sum_from_samples(samples: np.ndarray, q: float = QUANTILE) -> np.ndarray:
    """(a) Trayectorias: samples (series, muestras, 3) → percentil q de la suma de las 3 semanas."""
    return np.quantile(samples.sum(axis=-1), q, axis=-1)


def sum_of_quantiles(qvalues: np.ndarray, levels, q: float = QUANTILE) -> np.ndarray:
    """(b) Suma de cuantiles por paso: qvalues (series, 3, niveles). Es el cuantil de la suma si las
    3 semanas fueran comonótonas (correlación perfecta); en otro caso lo sobreestima (cota superior)."""
    per_step = np.stack([np.interp(q, levels, qvalues[i, h]) for i in range(qvalues.shape[0])
                         for h in range(qvalues.shape[1])]).reshape(qvalues.shape[:2])
    return per_step.sum(axis=1)


def samples_from_quantiles(qvalues: np.ndarray, levels, n: int = 500, seed: int = 0) -> np.ndarray:
    """Muestreo por paso a partir de las funciones cuantil (supuesto de independencia entre semanas):
    se interpola la inversa de la distribución en uniformes independientes. Las colas fuera de los
    niveles dados se cortan en el nivel extremo. Devuelve (series, n, 3), sin negativos."""
    rng = np.random.default_rng(seed)
    levels = np.asarray(levels, float)
    qv = np.maximum.accumulate(np.asarray(qvalues, float), axis=-1)   # cuantiles monótonos
    u = rng.uniform(levels[0], levels[-1], size=(qv.shape[0], n, qv.shape[1]))
    out = np.empty_like(u)
    for i in range(qv.shape[0]):
        for h in range(qv.shape[1]):
            out[i, :, h] = np.interp(u[i, :, h], levels, qv[i, h])
    return np.clip(out, 0, None)


def coverage(y3, S) -> float:
    """Fracción de filas con y3 conocido en las que S cubre la demanda (objetivo: 0,83)."""
    y3, S = np.asarray(y3, float), np.asarray(S, float)
    m = ~np.isnan(y3) & ~np.isnan(S)
    return float((y3[m] <= S[m]).mean())
