"""Arnés de evaluación: de niveles objetivo por fila a euros, con el simulador y los lotes de producción.

Todas las políticas pasan por aquí: mismo estado inicial, mismas 67 semanas, mismas 2 semanas de
arranque excluidas y mismo reparto en 17 lotes que pipeline.costs_batch.
"""
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from retail import config as C
from retail import pipeline, policy
from retail.metrics import wape

from .protocol import coverage, stream_weeks


@dataclass
class Forecast:
    """Salida común de todos los modelos, alineada con las filas de `fe` (índice de fe)."""
    name: str
    S: pd.Series                       # nivel objetivo (percentil 0,83 de y3) por fila de pedido
    mean: pd.Series | None = None      # previsión media de la semana de la fila, hecha desde t-3
    seconds: float = 0.0               # tiempo de cómputo (entrenamiento + inferencia)
    info: dict = field(default_factory=dict)


def forecast_target_levels(model, fx: pd.DataFrame, order_weeks) -> Forecast:
    """Interfaz común: `model.target_levels(fx, order_weeks)` devuelve un DataFrame con columnas S y
    (opcional) mean, indexado como las filas de `fx` de esas semanas. Para la fila de la semana t,
    el modelo solo puede usar datos hasta t-3 (protocol.context_end). Aquí se mide el tiempo."""
    t0 = time.perf_counter()
    out = model.target_levels(fx, list(order_weeks))
    secs = time.perf_counter() - t0
    return Forecast(model.name, out["S"], out.get("mean"), secs, getattr(model, "info", {}))


def dataset():
    """Datos limpios y variables (los mismos que usa el pipeline)."""
    return pipeline.dataset()


def stream_rows(fe: pd.DataFrame) -> pd.DataFrame:
    return fe[fe["week"].between(C.STREAM_START, C.STREAM_END)]


def batch_of_week() -> pd.Series:
    return pd.Series({w: b.number for b in pipeline.batches() for w in b.weeks}, name="batch")


def simulate(S: pd.Series, df: pd.DataFrame, fe: pd.DataFrame) -> pd.DataFrame:
    """Juega las 67 semanas con los niveles objetivo `S` (por fila de fe). Coste por semana."""
    weeks = stream_weeks()
    rows = stream_rows(fe)
    demand = policy._matrix(rows, "sales", weeks)
    state = policy.initial_state(df, demand.index)
    target = policy._matrix(rows.assign(S=S.reindex(rows.index)), "S", weeks).reindex(demand.index).fillna(0)
    return policy.simulate(demand, target, state)


def evaluate(fc: Forecast, df: pd.DataFrame, fe: pd.DataFrame) -> pd.DataFrame:
    """Métricas por lote: costes (sin las semanas de arranque), nivel de servicio, cobertura del
    cuantil, S / y3 y WAPE de la previsión media en semanas con stock."""
    w = simulate(fc.S, df, fe).iloc[policy.SETUP_WEEKS:].copy()
    w["batch"] = w["week"].map(batch_of_week())
    out = w.groupby("batch")[["demand", "sales", "lost", "holding", "shortage", "cost"]].sum()
    out["fill_rate"] = out["sales"] / out["demand"]

    rows = stream_rows(fe).assign(S=fc.S, batch=lambda d: d["week"].map(batch_of_week()))
    if fc.mean is not None:
        rows["mean"] = fc.mean
    extra = {}
    for b, r in rows.groupby("batch"):
        known = r[r["y3"].notna() & r["S"].notna()]
        extra[b] = {
            "coverage": coverage(known["y3"], known["S"]),
            "s_over_y3": float(known["S"].sum() / known["y3"].sum()),
            "wape": wape(r["demand_obs"], r["mean"]) if "mean" in r else np.nan,
        }
    out = out.join(pd.DataFrame(extra).T)
    out.insert(0, "model", fc.name)
    out["seconds"] = fc.seconds
    return out.reset_index()


def summary(res: pd.DataFrame) -> pd.DataFrame:
    """Totales por modelo (todos los lotes)."""
    g = res.groupby("model", sort=False)
    t = g[["cost", "holding", "shortage", "lost", "sales", "demand"]].sum()
    t["fill_rate"] = t["sales"] / t["demand"]
    t["coverage"] = g["coverage"].mean()
    t["s_over_y3"] = g["s_over_y3"].mean()
    t["wape"] = g["wape"].mean()
    t["seconds"] = g["seconds"].first()
    return t.drop(columns=["sales", "demand"])


def published_costs() -> pd.DataFrame:
    """Costes publicados por lote y política (protocol.PUBLISHED_DIR/batch_costs.csv), para la reproducción."""
    from .protocol import PUBLISHED_DIR
    p = pd.read_csv(PUBLISHED_DIR / "batch_costs.csv")
    return p.pivot_table(index="batch", columns="policy", values="cost")


def check_reproduction(res: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """Compara los costes por lote con los publicados, al céntimo. `names`: política publicada → modelo.

    Los costes son sumas de múltiplos de 0,2 € y 1 €, así que las diferencias de ~1e-13 son solo
    redondeo de coma flotante: se comparan los importes redondeados a céntimos (iguales o no).
    `attrs["ok_by_policy"]` dice qué política cuadra; `attrs["ok"]`, si cuadran todas; `attrs["max_abs_diff"]`,
    la mayor diferencia en € (redondeada a céntimos) y `attrs["bad_batches"]`, los lotes que no cuadran."""
    pub = published_costs()
    ours = res.pivot_table(index="batch", columns="model", values="cost")
    missing = [m for m in names.values() if m not in ours]
    if missing:
        raise KeyError(f"El resultado no tiene los modelos {missing}")
    cmp = pd.concat({p: pd.DataFrame({"publicado": pub[p], "arnés": ours[m]}) for p, m in names.items()}, axis=1)
    if cmp.isna().any().any():
        raise ValueError("Faltan lotes en el resultado o en los costes publicados")
    for p in names:
        cmp[(p, "dif")] = cmp[(p, "arnés")].round(2) - cmp[(p, "publicado")].round(2)
    cmp = cmp.sort_index(axis=1)
    dif = cmp.xs("dif", axis=1, level=1).round(2)
    cmp.attrs["ok_by_policy"] = {p: bool((dif[p] == 0).all()) for p in names}
    cmp.attrs["ok"] = all(cmp.attrs["ok_by_policy"].values())
    cmp.attrs["max_abs_diff"] = {p: float(dif[p].abs().max()) for p in names}
    cmp.attrs["bad_batches"] = {p: dif.index[dif[p] != 0].tolist() for p in names}
    return cmp
