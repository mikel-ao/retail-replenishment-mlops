"""Política de pedidos y simulación de inventario con las reglas de VN2.

Reglas (las de vendor/vn2/vn2_simulate.py):
- El pedido hecho antes de la semana k llega al empezar la semana k+2. Los pedidos en tránsito no cuestan.
- Ventas = mín(stock al empezar la semana, demanda). Lo que no se sirve se pierde (no hay pedidos pendientes).
- Coste: 0,2 € por unidad en estantería al final de la semana + 1 € por unidad de venta perdida.

Política de nivel objetivo (order-up-to): antes de la semana k se pide lo que falta para llegar a S_k, siendo
S_k el percentil config.QUANTILE_ALPHA (0,65; las versiones publicadas usaron 0,833) de la demanda de las
semanas k, k+1 y k+2 (lo que tiene que cubrir el pedido hasta que llegue el siguiente).
Pedido = máx(0, S_k − stock − pedidos en tránsito).
"""
import numpy as np
import pandas as pd

from .config import HOLDING_COST, ID_COLS, SHORTAGE_COST, STREAM_START

SETUP_WEEKS = 2   # las 2 primeras semanas no dependen de ningún pedido: no cuentan en el coste
MA_WEEKS = 13     # benchmark de VN2: media móvil de 13 semanas…
COVERAGE = 4      # …y nivel objetivo de 4 semanas de previsión


def _matrix(df: pd.DataFrame, col: str, weeks) -> pd.DataFrame:
    """Series × semanas. Las semanas antes de que un producto exista quedan a 0."""
    m = df.pivot_table(index=ID_COLS, columns="week", values=col, aggfunc="first", observed=True)
    return m.reindex(columns=weeks).fillna(0.0)


def initial_state(df: pd.DataFrame, index) -> dict:
    """Mismo punto de partida para todas las políticas: 2 semanas de demanda media en tienda y 1 en cada tránsito."""
    hist = df[df["week"].between(STREAM_START - pd.Timedelta(weeks=13), STREAM_START - pd.Timedelta(weeks=1))]
    w = hist.groupby(ID_COLS, observed=True)["demand_obs"].mean().reindex(index).fillna(0).round()
    return {"E": 2 * w.values, "T1": w.values.copy(), "T2": w.values.copy()}


def simulate(demand: pd.DataFrame, order_up_to: pd.DataFrame | None, state: dict,
             orders: pd.DataFrame | None = None) -> pd.DataFrame:
    """Juega las semanas de `demand` (series × semanas) con niveles objetivo `order_up_to`, o con pedidos
    ya decididos (`orders`, para comprobar el simulador contra el oficial). Coste por semana."""
    E, T1, T2 = (np.asarray(state[k], float).copy() for k in ("E", "T1", "T2"))
    rows = []
    for week in demand.columns:
        d = demand[week].to_numpy(float)
        if orders is not None:
            order = orders[week].to_numpy(float)
        else:
            order = np.maximum(0.0, np.round(order_up_to[week].to_numpy(float) - (E + T1 + T2)))
        start = E + T1
        sold = np.minimum(start, d)
        lost = d - sold
        E, T1, T2 = start - sold, T2, order
        rows.append({"week": week, "demand": d.sum(), "sales": sold.sum(), "lost": lost.sum(),
                     "end_inventory": E.sum(), "holding": HOLDING_COST * E.sum(),
                     "shortage": SHORTAGE_COST * lost.sum()})
    out = pd.DataFrame(rows)
    out["cost"] = out["holding"] + out["shortage"]
    return out


def benchmark_order_up_to(df: pd.DataFrame, weeks) -> pd.DataFrame:
    """Benchmark oficial de VN2: media móvil de 13 semanas desestacionalizada × factor de la semana ISO,
    nivel objetivo de 4 semanas. Usa la información hasta k-1. Los factores estacionales salen del
    histórico anterior a los lotes, para no mirar el futuro."""
    hist = df[df["week"] < STREAM_START]
    per_week = hist.groupby("week")["demand_obs"].mean()
    season = per_week.groupby(per_week.index.isocalendar().week.astype(int)).mean()
    season = (season / season.mean()).reindex(range(1, 54)).fillna(1.0)
    iso = lambda ws: season.loc[pd.DatetimeIndex(ws).isocalendar().week.astype(int).values].to_numpy()  # noqa: E731
    all_weeks = sorted(df["week"].unique())
    dem = df.pivot_table(index=ID_COLS, columns="week", values="demand_obs", aggfunc="first", observed=True
                         ).reindex(columns=all_weeks)
    deseason = dem / iso(all_weeks)
    out = {}
    for k in weeks:
        past = [w for w in all_weeks if k - pd.Timedelta(weeks=MA_WEEKS) <= w < k]
        base = deseason[past].mean(axis=1, skipna=True).fillna(0)
        future = pd.date_range(k, periods=COVERAGE, freq="7D")
        out[k] = base * iso(future).sum()
    return pd.DataFrame(out).reindex(columns=weeks).fillna(0.0)
