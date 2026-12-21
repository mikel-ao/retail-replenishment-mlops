"""Fase 1: decisiones en la validación de 2022 y evaluación en los lotes (con los cálculos pesados ya
hechos por experiments/phase1_runs.py).

Orden de las decisiones, todas con datos de 2022:
  1. Método de agregación del percentil de 3 semanas (a, b o c): el de cobertura más cercana al 83,3 %
     con p = 0,833 en las semanas de validación.
  2. Percentil: el de menor coste de validación en la rejilla (validation.GRID).
Después se fija y se evalúa en los 17 lotes con p = 0,833 (comparable con lo publicado) y con el elegido.
"""
import numpy as np
import pandas as pd

from retail import config as C

from . import classical as K
from . import harness
from . import validation as V
from .protocol import coverage, stream_weeks, validation_weeks


def load_classical(name: str, fe: pd.DataFrame, path) -> pd.DataFrame:
    fc = pd.read_parquet(path)
    return K.attach(fc, fe)


def classical_decisions(a: pd.DataFrame, df, fe, extend: bool = False) -> dict:
    """Método por calibración y percentil por coste, en la validación. Con `extend`, si el mínimo cae
    en el borde inferior de la rejilla se añaden percentiles de 0,05 en 0,05 hacia abajo (hasta 0,30)
    hasta que el mínimo quede dentro: la decisión sigue siendo solo de validación."""
    vweeks = validation_weeks()
    grid = list(V.GRID)
    offs = K.offsets(a, vweeks + stream_weeks(), grid + list(V.EXTENSION))
    val = a[a["week"].isin(vweeks)]
    calib = {m: coverage(val["y3"], K.target_levels(val, offs[m], C.CRITICAL_RATIO)) for m in "abc"}
    method = min(calib, key=lambda m: abs(calib[m] - C.CRITICAL_RATIO))
    rows = {}

    def run(p):
        S = K.target_levels(val, offs[method], p)
        rows[p] = {**V.cost_summary(S, df, fe, vweeks), **V.dwell(V.play(S, df, fe, vweeks))}

    for p in grid:
        run(p)
    for p in V.EXTENSION:
        best = min(rows, key=lambda q: rows[q]["cost"])
        if not extend or best != min(rows):
            break
        run(p)
    val_costs = pd.DataFrame(rows).T.sort_index()
    return {"calibration": calib, "method": method, "offsets": offs[method], "validation": val_costs,
            "p_star": V.choose_percentile(val_costs["cost"])}


def classical_stream(name: str, a: pd.DataFrame, dec: dict, df, fe) -> pd.DataFrame:
    """Coste por lote con p = 0,833 y con el percentil elegido en validación."""
    s = a[a["week"].isin(stream_weeks())]
    secs = float(s.groupby("week")["seconds"].first().sum())
    out = []
    for label, p in (("0,83", C.CRITICAL_RATIO), ("validación", dec["p_star"])):
        fc = harness.Forecast(f"{name} (p {label})", K.target_levels(s, dec["offsets"], p), s["f1"], secs)
        out.append(harness.evaluate(fc, df, fe).assign(p=p, percentile=label))
    return pd.concat(out, ignore_index=True)


def hybrid_validation(val: pd.DataFrame, df, fe) -> pd.DataFrame:
    """Coste de validación del híbrido por semilla y percentil (S de phase1_runs.py hibrido-val)."""
    rows = []
    vweeks = validation_weeks()
    for (seed, p), g in val.groupby(["seed", "p"]):
        S = g.set_index("row")["S"]
        played = V.play(S, df, fe, vweeks)
        rows.append({"seed": seed, "p": p, **V.cost_summary(S, df, fe, vweeks), **V.dwell(played)})
    return pd.DataFrame(rows)


def hybrid_stream(levels: pd.DataFrame, df, fe, label: str, p: float, lag: int = 1) -> pd.DataFrame:
    out = []
    for seed, g in levels.groupby("seed"):
        g = g.set_index("row")
        for name, col in ((f"sistema (retardo {lag})", "S"), (f"congelado (retardo {lag})", "S_frozen")):
            fc = harness.Forecast(f"{name} (p {label})", g[col])
            out.append(harness.evaluate(fc, df, fe).assign(seed=seed, p=p, percentile=label))
    return pd.concat(out, ignore_index=True)


def fixed_point(W_by_p: pd.Series) -> float:
    """Percentil p con p = b / (b + h·W(p)), interpolando W entre los puntos de la rejilla."""
    ps = np.array(W_by_p.index, float)
    implied = np.array([V.multiperiod_ratio(w) for w in W_by_p.values])
    diff = implied - ps                       # decrece con p: W crece con p
    i = np.where(np.sign(diff[:-1]) != np.sign(diff[1:]))[0]
    if len(i) == 0:
        return float(ps[np.argmin(np.abs(diff))])
    j = i[0]
    return float(ps[j] + (ps[j + 1] - ps[j]) * diff[j] / (diff[j] - diff[j + 1]))
