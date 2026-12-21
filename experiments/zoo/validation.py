"""Validación de 2022 para decidir métodos y percentiles sin mirar los 17 lotes.

Las 12 semanas de las 3 ventanas de backtest.py (10-10-2022 a 26-12-2022) se juegan con el mismo
simulador y las mismas reglas que los lotes: estado inicial de 2 semanas de demanda media en tienda y
1 en cada tránsito, y las 2 primeras semanas fuera del coste.

También mide cuánto tarda en venderse una unidad sobrante (FIFO), de donde sale el ratio crítico
«multiperiodo»: si una unidad que sobra paga de media W semanas de almacenaje antes de venderse,
cuesta h·W y el percentil que equilibra es b / (b + h·W). Con W = 1 es el 0,83 de siempre.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from retail import config as C
from retail import policy

from .protocol import coverage, validation_weeks

# Rejilla de percentiles; C.CRITICAL_RATIO (1/1,2 = 0,8333) es el ratio crítico de un periodo, el publicado
GRID = (0.60, 0.65, 0.70, 0.75, 0.80, C.CRITICAL_RATIO, 0.85)
# Ampliación hacia abajo, solo si el mínimo de validación cae en el borde (phase1.classical_decisions)
EXTENSION = (0.55, 0.50, 0.45, 0.40, 0.35, 0.30)


def initial_state_at(df: pd.DataFrame, start: pd.Timestamp, index) -> dict:
    """policy.initial_state para cualquier semana de inicio (allí está fijada a STREAM_START)."""
    hist = df[df["week"].between(start - pd.Timedelta(weeks=13), start - pd.Timedelta(weeks=1))]
    w = hist.groupby(C.ID_COLS, observed=True)["demand_obs"].mean().reindex(index).fillna(0).round()
    return {"E": 2 * w.values, "T1": w.values.copy(), "T2": w.values.copy()}


@dataclass
class Played:
    weekly: pd.DataFrame          # como policy.simulate (todas las semanas, arranque incluido)
    demand: pd.DataFrame          # series × semanas
    target: pd.DataFrame
    state: dict


def play(S: pd.Series, df: pd.DataFrame, fe: pd.DataFrame, weeks) -> Played:
    """Juega `weeks` con los niveles objetivo `S` (por fila de fe)."""
    weeks = list(weeks)
    rows = fe[fe["week"].between(weeks[0], weeks[-1])]
    demand = policy._matrix(rows, "sales", weeks)
    state = initial_state_at(df, weeks[0], demand.index)
    target = policy._matrix(rows.assign(S=S.reindex(rows.index)), "S", weeks).reindex(demand.index).fillna(0)
    return Played(policy.simulate(demand, target, state), demand, target, state)


def cost_summary(S: pd.Series, df, fe, weeks=None) -> dict:
    """Coste (sin las 2 semanas de arranque), nivel de servicio, cobertura y S / y3 de un periodo."""
    weeks = list(weeks or validation_weeks())
    p = play(S, df, fe, weeks)
    w = p.weekly.iloc[policy.SETUP_WEEKS:]
    agg = w[["demand", "sales", "lost", "holding", "shortage", "cost"]].sum()
    rows = fe[fe["week"].isin(weeks)].assign(S=S)
    known = rows[rows["y3"].notna() & rows["S"].notna()]
    return {**agg.to_dict(), "fill_rate": agg["sales"] / agg["demand"],
            "coverage": coverage(known["y3"], known["S"]), "s_over_y3": known["S"].sum() / known["y3"].sum()}


def dwell(p: Played) -> dict:
    """Semanas que paga de almacenaje cada unidad que sobra al final de alguna semana (FIFO).

    Se siguen las unidades por lotes de llegada; cada final de semana en estantería suma 1. Las que
    siguen sin vender al acabar el periodo están censuradas (su permanencia real es mayor)."""
    E0, T1, T2 = (np.asarray(p.state[k], float).copy() for k in ("E", "T1", "T2"))
    D, S = p.demand.to_numpy(float), p.target.to_numpy(float)
    sold_units = sold_weeks = 0.0
    cens_units = cens_weeks = 0.0
    held_total = 0.0
    for i in range(D.shape[0]):
        queue = [[E0[i], 1]] if E0[i] > 0 else []      # el stock inicial ya pasó un final de semana
        e, t1, t2 = E0[i], T1[i], T2[i]
        for k in range(D.shape[1]):
            order = max(0.0, np.round(S[i, k] - (e + t1 + t2)))
            if t1 > 0:
                queue.append([t1, 0])
            d = D[i, k]
            while d > 0 and queue:
                take = min(d, queue[0][0])
                if queue[0][1] > 0:
                    sold_units += take
                    sold_weeks += take * queue[0][1]
                queue[0][0] -= take
                d -= take
                if queue[0][0] <= 0:
                    queue.pop(0)
            for c in queue:
                c[1] += 1
                held_total += c[0]
            e = sum(c[0] for c in queue)
            t1, t2 = t2, order
        for units, weeks in queue:
            cens_units += units
            cens_weeks += units * weeks
    units = sold_units + cens_units
    return {"W": (sold_weeks + cens_weeks) / units, "W_sold": sold_weeks / max(sold_units, 1),
            "censored_share": cens_units / units, "held_unit_weeks": held_total}


def multiperiod_ratio(W: float) -> float:
    return C.SHORTAGE_COST / (C.SHORTAGE_COST + C.HOLDING_COST * W)


def choose_percentile(costs: pd.Series) -> float:
    """El percentil de la rejilla con menor coste de validación."""
    return float(costs.idxmin())
