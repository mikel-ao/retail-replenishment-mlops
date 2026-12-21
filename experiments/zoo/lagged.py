"""Variables del híbrido con otro retardo mínimo (MIN_LAG), sin tocar src/retail.

`features.build_features` y `hybrid.add_prophet_features` leen MIN_LAG (y features.LAGS) del módulo en
el momento de la llamada. `information_lag(k)` los sustituye temporalmente, así que se usa exactamente
el mismo código de variables con otra información:

- k = 3 (producción): la fila t usa ventas hasta t-3.
- k = 1 (regla de VN2): la fila t usa ventas hasta t-1, lo que se sabe al pedir antes de la semana t.

El objetivo no cambia: la media de la semana t y el percentil 0,83 de y3 = d_t + d_{t+1} + d_{t+2}.
"""
from contextlib import contextmanager

import pandas as pd

from retail import features, hybrid

PRODUCTION_LAG = 3


def lags_for(k: int) -> list[int]:
    """Los mismos retardos que features.LAGS, contados desde k: [k, k+1, k+2, k+5, 13, 52]."""
    return [k, k + 1, k + 2, k + 5, 13, 52]


@contextmanager
def information_lag(k: int):
    saved = features.MIN_LAG, features.LAGS, hybrid.MIN_LAG
    features.MIN_LAG, features.LAGS, hybrid.MIN_LAG = k, lags_for(k), k
    try:
        yield
    finally:
        features.MIN_LAG, features.LAGS, hybrid.MIN_LAG = saved


def build_features(df: pd.DataFrame, k: int) -> pd.DataFrame:
    with information_lag(k):
        return features.build_features(df)


def add_prophet_features(fe: pd.DataFrame, comp: pd.DataFrame, k: int) -> pd.DataFrame:
    with information_lag(k):
        return hybrid.add_prophet_features(fe, comp)
