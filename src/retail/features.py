"""Variables para el modelo global por serie.

Regla de oro: todas las variables de ventas van desplazadas al menos MIN_LAG (3) semanas, porque al
pedir en la semana t solo se conocen las ventas hasta t-1 y el pedido tiene que cubrir hasta t+2.
Con ese desplazamiento, la predicción de una fila es la que se habría hecho 3 semanas antes.
"""
import numpy as np
import pandas as pd
from dateutil.easter import easter

from .config import HIERARCHY, ID_COLS, MIN_LAG

LAGS = [MIN_LAG, MIN_LAG + 1, MIN_LAG + 2, MIN_LAG + 5, 13, 52]
WINDOWS = [4, 8, 13, 26]


def _week_of(d: pd.Timestamp) -> pd.Timestamp:
    return (d - pd.Timedelta(days=d.weekday())).normalize()


def holiday_weeks(years) -> pd.DataFrame:
    """Lunes de las semanas con festivos de EE. UU. que mueven el consumo."""
    rows = []
    for y in years:
        nov1 = pd.Timestamp(y, 11, 1)
        thanksgiving = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7 + 21)
        rows += [
            ("thanksgiving", _week_of(thanksgiving)),
            ("christmas", _week_of(pd.Timestamp(y, 12, 25))),
            ("easter", _week_of(pd.Timestamp(easter(y)))),
            ("july4", _week_of(pd.Timestamp(y, 7, 4))),
        ]
    return pd.DataFrame(rows, columns=["holiday", "week"])


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Añade lags, medias móviles, calendario y jerarquía. Las ventas sin stock cuentan como desconocidas."""
    df = df.sort_values(ID_COLS + ["week"]).copy()
    g = df.groupby(ID_COLS, sort=False)["demand_obs"]

    for k in LAGS:
        df[f"lag_{k}"] = g.shift(k)
    base = g.shift(MIN_LAG)
    gb = base.groupby([df[c] for c in ID_COLS], sort=False)
    for w in WINDOWS:
        df[f"ma_{w}"] = gb.transform(lambda s: s.rolling(w, min_periods=1).mean())
    df["std_8"] = gb.transform(lambda s: s.rolling(8, min_periods=2).std())
    df["zero_share_13"] = (base.eq(0).astype(float).where(base.notna())
                           .groupby([df[c] for c in ID_COLS], sort=False)
                           .transform(lambda s: s.rolling(13, min_periods=1).mean()))
    oos = (~df["in_stock"].fillna(True).astype(bool)).astype(float)
    df["oos_share_13"] = (oos.groupby([df[c] for c in ID_COLS], sort=False).shift(MIN_LAG)
                          .groupby([df[c] for c in ID_COLS], sort=False)
                          .transform(lambda s: s.rolling(13, min_periods=1).mean()))
    df["age_weeks"] = df.groupby(ID_COLS, sort=False).cumcount()

    iso = df["week"].dt.isocalendar()
    df["weekofyear"] = iso.week.astype(int)
    df["month"] = df["week"].dt.month
    hol = holiday_weeks(range(df["week"].dt.year.min(), df["week"].dt.year.max() + 2))
    for name, weeks in hol.groupby("holiday")["week"]:
        df[f"is_{name}"] = df["week"].isin(set(weeks)).astype(int)
        df[f"is_{name}_prev"] = (df["week"] + pd.Timedelta(weeks=1)).isin(set(weeks)).astype(int)

    # Objetivo del modelo cuantílico (no es una variable): demanda acumulada de t, t+1 y t+2,
    # lo que tiene que cubrir un pedido hecho antes de la semana t. Desconocido si alguna semana no tuvo stock.
    g_fut = df.groupby(ID_COLS, sort=False)["demand_obs"]
    df["y3"] = df["demand_obs"] + g_fut.shift(-1) + g_fut.shift(-2)

    for c in ID_COLS + HIERARCHY:
        df[c] = df[c].astype("category")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Variables del modelo. Store y Product se excluyen: con ellas no mejora y aumenta el riesgo de memorizar series."""
    skip = {"week", "sales", "in_stock", "demand_obs", "y3", *ID_COLS}
    return [c for c in df.columns if c not in skip and not c.startswith("pred_")]
