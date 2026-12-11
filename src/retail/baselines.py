"""Modelos de referencia. Todos usan solo información de t-3 o antes, igual que el modelo."""
import numpy as np
import pandas as pd

from .config import ID_COLS, MIN_LAG


def moving_average(df: pd.DataFrame, window: int = 13) -> pd.Series:
    """Media de las últimas `window` semanas con stock, desplazada MIN_LAG semanas."""
    g = df.groupby(ID_COLS, sort=False)["demand_obs"]
    return g.transform(lambda s: s.shift(MIN_LAG).rolling(window, min_periods=1).mean())


def seasonal_naive(df: pd.DataFrame) -> pd.Series:
    """Venta de la misma semana del año anterior; si no hay, media móvil de 13 semanas."""
    lag52 = df.groupby(ID_COLS, sort=False)["demand_obs"].shift(52)
    return lag52.fillna(moving_average(df, 13))


def seasonal_moving_average(df: pd.DataFrame, train_end: pd.Timestamp, window: int = 13) -> pd.Series:
    """Réplica del benchmark de VN2: media móvil de 13 semanas desestacionalizada × factor de la semana ISO.

    Los factores estacionales se calculan solo con datos hasta `train_end`, para no mirar el futuro.
    """
    iso = df["week"].dt.isocalendar().week.astype(int)
    hist = df[df["week"] <= train_end]
    per_week = hist.groupby("week")["demand_obs"].mean()
    season = per_week.groupby(per_week.index.isocalendar().week.astype(int)).mean()
    season = (season / season.mean()).reindex(range(1, 54)).fillna(1.0)
    factor = iso.map(season).astype(float).values
    deseason = df["demand_obs"] / factor
    base = deseason.groupby([df[c] for c in ID_COLS], sort=False).transform(
        lambda s: s.shift(MIN_LAG).rolling(window, min_periods=1).mean())
    return base * factor
