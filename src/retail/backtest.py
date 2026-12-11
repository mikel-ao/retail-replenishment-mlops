"""Backtesting con ventanas temporales: se entrena con el pasado y se evalúa en la ventana siguiente."""
from typing import Callable

import pandas as pd

from .config import BATCH_WEEKS, TRAIN_END
from .metrics import report


def windows(end: pd.Timestamp = TRAIN_END, n: int = 3, size: int = BATCH_WEEKS) -> list[tuple]:
    """Las `n` últimas ventanas de `size` semanas que terminan en `end`, en orden cronológico."""
    out = []
    for i in range(n, 0, -1):
        start = end - pd.Timedelta(weeks=size * i - 1)
        out.append((start, start + pd.Timedelta(weeks=size - 1)))
    return out


def run(df: pd.DataFrame, models: dict[str, Callable], wins: list[tuple] | None = None) -> pd.DataFrame:
    """Evalúa cada modelo en cada ventana.

    Cada modelo es una función f(df, start) que devuelve una predicción para todas las filas usando
    solo datos anteriores a `start` para entrenar. Solo se puntúan las semanas con stock.
    """
    wins = wins or windows()
    rows = []
    for start, end in wins:
        mask = df["week"].between(start, end)
        for name, f in models.items():
            yhat = f(df, start)
            sub = df.loc[mask]
            r = report(sub["demand_obs"], yhat[mask])
            rows.append({"model": name, "start": start.date(), **r.to_dict()})
    return pd.DataFrame(rows)
