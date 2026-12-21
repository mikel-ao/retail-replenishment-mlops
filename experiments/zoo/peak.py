"""Fase 3: variable «semanas desde el pico de la temporada» para el híbrido (sin tocar src/retail).

Definición exacta, para la fila de la serie s en la semana de pedido t:

  1. D_g(w): demanda semanal del grupo g = DepartmentGroup de s (el nivel de Prophet), corregida de
     roturas como en data.aggregate_demand (venta media de las series con stock × series activas).
  2. M_g(w) = media de D_g en w-2, w-1 y w (media móvil de 3 semanas hacia atrás; no mira el futuro).
  3. weeks_since_peak(s, t) = (t-1) − argmax_w { M_g(w) : t-26 ≤ w ≤ t-1 }, en semanas (0 a 25).
     Si hay empate, el máximo más reciente.

Solo usa datos hasta t-1, lo que se sabe al pedir según VN2 (en el híbrido de retardo 3 las demás
variables siguen acabando en t-3). En enero vale ~2-4 semanas (el pico es la Navidad) y crece cuando la
temporada se aleja; la idea es que el modelo aprenda cuánto cae la demanda tras el pico, que es donde el
híbrido sobreestima (cuaderno 04).
"""
import numpy as np
import pandas as pd

from retail.data import aggregate_demand

LEVEL = "DepartmentGroup"
SMOOTH = 3
LOOKBACK = 26
NAME = "weeks_since_peak"


def group_weeks_since_peak(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla (grupo, semana t) → weeks_since_peak, con datos hasta t-1."""
    agg = aggregate_demand(df, LEVEL).sort_values([LEVEL, "week"])
    out = []
    for g, d in agg.groupby(LEVEL, observed=True):
        d = d.set_index("week")["demand"].asfreq("7D")
        m = d.rolling(SMOOTH, min_periods=1).mean().to_numpy()
        weeks = d.index
        vals = np.full(len(weeks), np.nan)
        for i in range(1, len(weeks)):            # fila t = weeks[i]; datos hasta weeks[i-1]
            lo = max(0, i - LOOKBACK)
            win = m[lo:i]
            if np.isnan(win).all():
                continue
            j = lo + (len(win) - 1 - int(np.nanargmax(win[::-1])))   # el máximo más reciente
            vals[i] = (i - 1) - j
        out.append(pd.DataFrame({LEVEL: g, "week": weeks, NAME: vals}))
    return pd.concat(out, ignore_index=True)


def add_feature(fe: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Añade la columna a las filas de fe (mismo índice). La recoge feature_columns automáticamente."""
    tab = group_weeks_since_peak(df)
    tab[LEVEL] = tab[LEVEL].astype(fe[LEVEL].dtype)
    out = fe.drop(columns=[NAME], errors="ignore").merge(tab, on=[LEVEL, "week"], how="left")
    out.index = fe.index
    return out
