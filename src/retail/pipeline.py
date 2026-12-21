"""Producción simulada por lotes de 4 semanas (2023-01-02 → 2024-04-08, 17 lotes).

Cada lote se divide en pasos, uno por tarea de Airflow (los DAGs solo llaman a estas funciones):
  ingest    llegan las ventas reales y el indicador de stock del lote             DAG vn2_ingesta
  predict   previsiones a 3 semanas vista del champion y del modelo congelado     DAG vn2_ingesta
  monitor   calidad, WAPE, drift (Evidently) y decisión                           DAG vn2_monitorizacion
  costs     coste en € de la política de pedidos: sistema, congelado y benchmark   DAG vn2_monitorizacion
  duel      challenger entrenado sin las 2 últimas semanas del lote; compite      DAG vn2_entrenamiento
            contra el champion en esas 2 semanas, que ninguno ha visto
  promote   si gana: se reentrena con el lote completo y pasa a @champion         DAG vn2_despliegue
`run_batch` encadena todo para la simulación sin Airflow (scripts/simulate.py).
"""
from dataclasses import dataclass
from functools import lru_cache

import mlflow
import numpy as np
import pandas as pd

from . import config as C
from . import db, hybrid, models, monitor, policy, registry
from .data import load_clean
from .features import build_features
from .metrics import wape


@dataclass(frozen=True)
class Batch:
    number: int
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def weeks(self) -> list:
        return list(pd.date_range(self.start, self.end, freq="7D"))


def batches() -> list[Batch]:
    out, start, n = [], C.STREAM_START, 1
    while start <= C.STREAM_END:
        end = min(start + pd.Timedelta(weeks=C.BATCH_WEEKS - 1), C.STREAM_END)
        out.append(Batch(n, start, end))
        start, n = end + pd.Timedelta(weeks=1), n + 1
    return out


def get_batch(number: int) -> Batch:
    return next(b for b in batches() if b.number == number)


def batch_for_date(date) -> Batch:
    """El lote al que pertenece una fecha (la fecha lógica de Airflow es el inicio del lote)."""
    d = pd.Timestamp(date).tz_localize(None).normalize()
    for b in batches():
        if b.start <= d <= b.end + pd.Timedelta(days=6):
            return b
    raise ValueError(f"{d.date()} no cae en ningún lote ({C.STREAM_START.date()} → {C.STREAM_END.date()})")


@lru_cache(maxsize=1)
def dataset():
    """Datos limpios y variables de todo el periodo. Las variables solo usan t-3 o antes, así que
    calcularlas una vez con todo el histórico no filtra el futuro."""
    df = load_clean()
    return df, build_features(df)


def model_input(fe: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    cols = ["week", *C.HIERARCHY, *[f for f in features if f not in C.HIERARCHY and not f.startswith("p_")]]
    return registry.to_api_input(fe[cols])


def _version(alias: str):
    return mlflow.MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, alias)


def wape_ref(version) -> float:
    """WAPE de referencia de un modelo: tag `wape_ref` o, en el champion inicial, su WAPE de validación."""
    if "wape_ref" in version.tags:
        return float(version.tags["wape_ref"])
    return float(mlflow.get_run(version.run_id).data.metrics["val_hybrid_wape"])


def _rows(b: Batch) -> pd.DataFrame:
    _, fe = dataset()
    return fe[fe["week"].between(b.start, b.end)].copy()


# ---------------------------------------------------------------- 1. ingesta
def ingest(number: int) -> dict:
    """Guarda ventas reales e indicador de stock del lote. Idempotente: repetirlo no duplica nada."""
    b = get_batch(number)
    df, _ = dataset()
    cur = _rows(b)
    db.delete_batch(b.number, [w.date() for w in b.weeks])
    q = monitor.quality_report(cur, df.groupby(C.ID_COLS).ngroups, b.weeks)
    actuals = cur[["week", "Store", "Product", "sales", "in_stock"]].rename(
        columns={"Store": "store", "Product": "product"})
    actuals["week"] = actuals["week"].dt.date
    actuals["in_stock"] = actuals["in_stock"].astype(object).where(actuals["in_stock"].notna(), None)
    db.insert_df("actuals", actuals)
    print(f"Lote {b.number} ({b.start.date()} → {b.end.date()}): {q}")
    return {"batch": b.number, **q}


# ------------------------------------------------------------ 2. previsiones
def predict(number: int) -> dict:
    """Previsiones del champion y del congelado para las semanas del lote."""
    b = get_batch(number)
    cur = _rows(b)
    out = {}
    for alias in ("champion", "frozen"):
        v = _version(alias)
        m = registry.load(alias)
        yhat = m.predict(model_input(cur, m.unwrap_python_model().features))
        db.insert_df("predictions", pd.DataFrame({
            "batch": b.number, "week": cur["week"].dt.date, "store": cur["Store"].astype(int),
            "product": cur["Product"].astype(int), "model": alias, "model_version": str(v.version), "yhat": yhat}))
        out[alias] = str(v.version)
    print(f"Lote {b.number}: previsiones guardadas {out}")
    return out


def _with_predictions(b: Batch) -> pd.DataFrame:
    """Filas del lote con las previsiones guardadas en la base de datos."""
    p = db.read("SELECT week, store, product, model, yhat FROM predictions WHERE batch = :b", {"b": b.number})
    p["week"] = pd.to_datetime(p["week"])
    p = p.pivot_table(index=["week", "store", "product"], columns="model", values="yhat").reset_index()
    cur = _rows(b).assign(store=lambda d: d["Store"].astype(int), product=lambda d: d["Product"].astype(int))
    cur = cur.merge(p, on=["week", "store", "product"], how="left")
    return cur.rename(columns={"champion": "prediction", "frozen": "prediction_frozen"})


# -------------------------------------------------------- 3. monitorización
def monitor_batch(number: int) -> dict:
    b = get_batch(number)
    df, fe = dataset()
    cur = _with_predictions(b)
    q = monitor.quality_report(cur, df.groupby(C.ID_COLS).ngroups, b.weeks)
    champ = _version("champion")
    m = {"batch": b.number, "batch_start": b.start.date(), "batch_end": b.end.date(), **q,
         "wape": None, "wape_ref": None, "wape_ratio": None, "bias": None, "wape_frozen": None,
         "drift_share": None, "drift_pred": None, "cost_champion": None, "cost_frozen": None,
         "model_version": str(champ.version)}
    drift, snap = None, None
    if q["quality_ok"]:
        m.update(monitor.performance(cur))
        m["wape_ref"] = wape_ref(champ)
        m["wape_ratio"] = m["wape"] / m["wape_ref"]
        model = registry.load("champion")
        pm = model.unwrap_python_model()
        cutoff = pd.Timestamp(champ.tags.get("cutoff", str(C.TRAIN_END.date())))
        ref = fe[fe["week"].between(cutoff - pd.Timedelta(weeks=C.REF_WEEKS - 1), cutoff)].copy()
        ref["prediction"] = model.predict(model_input(ref, pm.features))
        drift, snap = monitor.drift_report(hybrid.add_prophet_features(ref, pm.comp),
                                           hybrid.add_prophet_features(cur, pm.comp))
        feats = {k: v for k, v in drift.items() if k != "prediction"}
        m["drift_share"] = sum(v > C.DRIFT_THRESHOLD for v in feats.values()) / len(feats)
        m["drift_pred"] = bool(drift["prediction"] > C.DRIFT_THRESHOLD)
    m["decision"] = monitor.decide(q["quality_ok"], m["wape_ratio"], m["drift_share"])
    with db.engine().begin() as c:
        c.execute(db.table("batch_metrics").delete().where(db.table("batch_metrics").c.batch == b.number))
    db.insert_row("batch_metrics", m)
    monitor.log_to_mlflow(m, drift, snap)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()
           if k in ("batch", "pct_oos", "wape", "wape_ref", "wape_frozen", "drift_share", "decision")})
    return m


# ---------------------------------------------------------------- 3b. costes
def costs_batch(number: int) -> dict:
    """Coste de la política de pedidos hasta el final del lote, con las reglas de VN2, para 3 políticas:
    sistema (el champion de cada lote), congelado y benchmark oficial. Se guarda el coste del lote.

    Se simula desde el primer lote cada vez: el stock de un lote depende de los pedidos de los anteriores."""
    b = get_batch(number)
    df, fe = dataset()
    weeks = list(pd.date_range(C.STREAM_START, b.end, freq="7D"))
    rows = fe[fe["week"].between(C.STREAM_START, b.end)]
    demand = policy._matrix(rows, "sales", weeks)
    index = demand.index
    state = policy.initial_state(df, index)

    hist = db.read("SELECT batch, model_version FROM batch_metrics WHERE batch <= :b", {"b": number})
    missing = sorted(set(range(1, number + 1)) - set(hist["batch"]))
    if missing:
        # Sin el champion de un lote no se puede simular su inventario, y los costes siguientes saldrían mal
        raise ValueError(f"Faltan las métricas de los lotes {missing}: ejecútalos antes que el lote {number}")
    champ_of_batch = dict(zip(hist["batch"], hist["model_version"], strict=True))
    frozen_v = str(_version("frozen").version)

    def q_target(version: str, mask) -> pd.Series:
        m = registry.load_version(version)
        r = rows[mask]
        return pd.Series(m.predict(model_input(r, m.unwrap_python_model().features), params={"kind": "q_target"}),
                         index=r.index)

    s_champ = pd.Series(np.nan, index=rows.index)
    for v in sorted(set(champ_of_batch.values()), key=int):
        bs = [get_batch(n) for n, vv in champ_of_batch.items() if vv == v]
        mask = np.zeros(len(rows), bool)
        for bb in bs:
            mask |= rows["week"].between(bb.start, bb.end).to_numpy()
        s_champ.loc[rows.index[mask]] = q_target(v, mask)
    s_frozen = q_target(frozen_v, np.ones(len(rows), bool))
    targets = {
        "sistema": policy._matrix(rows.assign(S=s_champ), "S", weeks).reindex(index).fillna(0),
        "congelado": policy._matrix(rows.assign(S=s_frozen), "S", weeks).reindex(index).fillna(0),
        "benchmark": policy.benchmark_order_up_to(df, weeks).reindex(index).fillna(0),
    }
    out = {}
    for name, S in targets.items():
        w = policy.simulate(demand, S, state)
        w = w.iloc[policy.SETUP_WEEKS:]
        w = w[w["week"].between(b.start, b.end)]
        agg = w[["demand", "sales", "lost", "holding", "shortage", "cost"]].sum()
        out[name] = {"batch": b.number, "policy": name, "batch_start": b.start.date(), **agg.to_dict(),
                     "fill_rate": float(agg["sales"] / agg["demand"]) if agg["demand"] else None}
    with db.engine().begin() as c:
        t = db.table("batch_costs")
        c.execute(t.delete().where(t.c.batch == b.number))
        c.execute(t.insert(), list(out.values()))
        bm = db.table("batch_metrics")
        c.execute(bm.update().where(bm.c.batch == b.number).values(
            cost_champion=out["sistema"]["cost"], cost_frozen=out["congelado"]["cost"]))
    print(f"Lote {b.number}: coste " + ", ".join(f"{k} {v['cost']:,.0f} €" for k, v in out.items()))
    return {k: round(v["cost"], 1) for k, v in out.items()}


# ------------------------------------------------------------------ 4. duelo
def _fit_hybrid(cutoff: pd.Timestamp):
    """Prophet, XGBoost de la media y XGBoost cuantílico, entrenados con las semanas anteriores a `cutoff`."""
    df, fe = dataset()
    comp = hybrid.fit_prophet_components(df, cutoff)
    fx = hybrid.add_prophet_features(fe, comp)
    train = fx[fx["week"] < cutoff]
    return models.fit_xgb(train), comp, fx, train


def duel(number: int, trigger: str = "manual") -> dict:
    """Challenger entrenado sin las últimas semanas del lote contra el champion en esas semanas."""
    b = get_batch(number)
    champ = _version("champion")
    duel_start = b.end - pd.Timedelta(weeks=C.DUEL_WEEKS - 1)
    ch_model, _, fx, _ = _fit_hybrid(duel_start)
    hold = fx[fx["week"].between(duel_start, b.end)]
    wape_ch = wape(hold["demand_obs"], models.predict_xgb(ch_model, hold))
    m_champ = registry.load("champion")
    wape_champ = wape(hold["demand_obs"], m_champ.predict(model_input(hold, m_champ.unwrap_python_model().features)))
    win = wape_ch <= wape_champ * (1 - C.PROMOTION_MIN_GAIN)
    r = {"batch": b.number, "promote": bool(win), "wape_challenger": wape_ch, "wape_champion": wape_champ,
         "champion_version": str(champ.version), "trigger": trigger}
    if not win:
        db.insert_row("model_events", {
            "batch": b.number, "batch_start": b.start.date(), "event": "rejected", "version": None,
            "champion_version": str(champ.version), "wape_candidate": wape_ch, "wape_champion": wape_champ,
            "detail": f"{trigger}: {wape_ch:.3f} no mejora {wape_champ:.3f}"})
    print(f"Lote {b.number}: challenger {wape_ch:.3f} frente a champion {wape_champ:.3f} → "
          f"{'PROMOCIONAR' if win else 'rechazado'}")
    return r


# -------------------------------------------------------------- 5. despliegue
def promote(number: int, duel_result: dict) -> str:
    """Reentrena con el lote completo, registra la versión nueva y la pone como @champion."""
    b = get_batch(number)
    cutoff = b.end + pd.Timedelta(weeks=1)
    model, comp, fx, train = _fit_hybrid(cutoff)
    q_model = models.fit_quantile(fx, cutoff, model.features_, alpha=C.QUANTILE_ALPHA)
    r = duel_result
    version = registry.log_hybrid(
        model, comp, train, cutoff=b.end, q_model=q_model,
        metrics={"duel_wape_challenger": r["wape_challenger"], "duel_wape_champion": r["wape_champion"]},
        tags={"stage": "retrain", "batch": str(b.number), "trigger": r["trigger"]},
        aliases=("champion",), version_tags={"wape_ref": str(r["wape_challenger"])})
    db.insert_row("model_events", {
        "batch": b.number, "batch_start": b.start.date(), "event": "promoted", "version": version,
        "champion_version": r["champion_version"], "wape_candidate": r["wape_challenger"],
        "wape_champion": r["wape_champion"],
        "detail": f"{r['trigger']}: {r['wape_challenger']:.3f} < {r['wape_champion']:.3f}"})
    print(f"Lote {b.number}: v{version} es el nuevo @champion")
    return version


def run_batch(number: int) -> dict:
    """El lote completo, sin Airflow."""
    ingest(number)
    predict(number)
    m = monitor_batch(number)
    costs_batch(number)
    if m["decision"].startswith("retrain"):
        r = duel(number, m["decision"])
        if r["promote"]:
            promote(number, r)
    return m


def reset() -> None:
    """Deja la simulación como al principio: tablas vacías y @champion apuntando al modelo congelado."""
    db.reset()
    mlflow.MlflowClient().set_registered_model_alias(registry.MODEL_NAME, "champion", _version("frozen").version)
