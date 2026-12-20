"""Las tres políticas publicadas, recalculadas fuera del stack (sin MLflow ni Postgres).

- Benchmark: policy.benchmark_order_up_to, tal cual.
- Congelado: el híbrido v1 (train_initial.py) en todos los lotes.
- Sistema: en cada lote, el champion que tenía ese lote. No se repiten los duelos: se toman las
  promociones publicadas (docs/export/model_events.csv) y se reentrena cada versión con su mismo corte,
  como promote() (Prophet con lo anterior al corte, XGBoost de la media y cuantílico con fit_quantile).

`feature_fn` permite entrenar variantes del híbrido con variables extra (fase 3) sin tocar el pipeline.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from retail import config as C
from retail import hybrid, models, pipeline, policy

CACHE = Path(__file__).resolve().parents[1] / "cache"


def promotions() -> pd.DataFrame:
    """Versión, lote en el que se promocionó y corte de entrenamiento. v1 es el modelo inicial."""
    ev = pd.read_csv(C.ROOT / "docs" / "export" / "model_events.csv")
    ev = ev[ev["event"] == "promoted"][["batch", "version"]].astype(int)
    rows = [{"version": 1, "promoted_in": 0, "cutoff": C.STREAM_START}]
    for _, r in ev.sort_values("batch").iterrows():
        b = pipeline.get_batch(int(r["batch"]))
        rows.append({"version": int(r["version"]), "promoted_in": b.number,
                     "cutoff": b.end + pd.Timedelta(weeks=1)})
    return pd.DataFrame(rows)


def champion_of_batch() -> dict[int, int]:
    """Lote → versión que lo predijo: la última promocionada en un lote anterior."""
    p = promotions()
    out = {}
    for b in pipeline.batches():
        out[b.number] = int(p[p["promoted_in"] < b.number]["version"].iloc[-1])
    return out


def train_version(df, fe, cutoff: pd.Timestamp, feature_fn=None):
    """Prophet + XGBoost media + XGBoost cuantílico con lo anterior a `cutoff` (como promote())."""
    comp = hybrid.fit_prophet_components(df, cutoff)
    fx = hybrid.add_prophet_features(fe, comp)
    if feature_fn is not None:
        fx = feature_fn(fx)
    train = fx[fx["week"] < cutoff]
    model = models.fit_xgb(train)
    q_model = models.fit_quantile(fx, cutoff, model.features_)
    return model, q_model, fx


def predict_version(df, fe, cutoff, rows_mask, feature_fn=None, tag: str = "hybrid") -> pd.DataFrame:
    """S (cuantílico) y media para las filas de `rows_mask`, con caché en disco por corte y variante."""
    path = CACHE / f"{tag}_{pd.Timestamp(cutoff).date()}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    t0 = time.perf_counter()
    model, q_model, fx = train_version(df, fe, cutoff, feature_fn)
    r = fx[rows_mask]
    out = pd.DataFrame({"S": models.predict_xgb(q_model, r), "mean": models.predict_xgb(model, r)})
    out["seconds"] = time.perf_counter() - t0
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out


def predict_registered(fe, version: int, rows_mask) -> pd.DataFrame:
    """S y media con la versión registrada en MLflow (la que usó el pipeline), como costs_batch.
    Necesita el stack (postgres, minio y mlflow) levantado. Con caché en disco."""
    path = CACHE / f"registry_v{version}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from retail import registry
    m = registry.load_version(version)
    r = fe[rows_mask]
    x = pipeline.model_input(r, m.unwrap_python_model().features)
    out = pd.DataFrame({"S": m.predict(x, params={"kind": "q83"}), "mean": m.predict(x)}, index=r.index)
    out["seconds"] = 0.0
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out


class Hybrid:
    """El híbrido. `retrain=True` es el sistema (champion de cada lote); `False`, el congelado (v1).
    `source="registry"` usa los modelos registrados en MLflow; `"retrain"`, los reentrena aquí."""

    def __init__(self, df, retrain: bool, source: str = "retrain", feature_fn=None, tag: str = "hybrid",
                 name: str | None = None):
        self.df, self.retrain, self.source, self.feature_fn, self.tag = df, retrain, source, feature_fn, tag
        self.name = name or ("sistema" if retrain else "congelado")
        self.info = {}

    def target_levels(self, fe, order_weeks) -> pd.DataFrame:
        mask = fe["week"].isin(order_weeks)
        week_batch = {w: b.number for b in pipeline.batches() for w in b.weeks}
        version_of = champion_of_batch() if self.retrain else {b: 1 for b in week_batch.values()}
        cutoffs = promotions().set_index("version")["cutoff"]
        parts, secs = [], 0.0
        for v in sorted(set(version_of.values())):
            weeks = [w for w, b in week_batch.items() if version_of[b] == v and w in set(order_weeks)]
            if self.source == "registry":
                pred = predict_registered(fe, v, mask)
            else:
                pred = predict_version(self.df, fe, cutoffs[v], mask, self.feature_fn, self.tag)
            secs += float(pred["seconds"].iloc[0])
            parts.append(pred.loc[fe.index[mask & fe["week"].isin(weeks)], ["S", "mean"]])
        self.info = {"versions": version_of, "train_seconds": secs}
        return pd.concat(parts).sort_index()


class Benchmark:
    """Benchmark de VN2 (policy.benchmark_order_up_to). Ojo: usa la demanda hasta t-1, no hasta t-3."""
    name = "benchmark"
    info: dict = {}

    def __init__(self, df):
        self.df = df

    def target_levels(self, fe, order_weeks) -> pd.DataFrame:
        S = policy.benchmark_order_up_to(self.df, list(order_weeks))
        # Previsión media de la semana t = nivel de 4 semanas × factor de t / suma de factores de t..t+3
        hist = self.df[self.df["week"] < C.STREAM_START]
        per_week = hist.groupby("week")["demand_obs"].mean()
        season = per_week.groupby(per_week.index.isocalendar().week.astype(int)).mean()
        season = (season / season.mean()).reindex(range(1, 54)).fillna(1.0)
        f = lambda w: float(season.loc[int(pd.Timestamp(w).isocalendar().week)])  # noqa: E731
        share = {w: f(w) / sum(f(w + pd.Timedelta(weeks=k)) for k in range(policy.COVERAGE)) for w in S.columns}
        mean = S * pd.Series(share)
        rows = fe[fe["week"].isin(order_weeks)]
        return pd.DataFrame({"S": _lookup(S, rows), "mean": _lookup(mean, rows)}, index=rows.index).fillna(0.0)


def _lookup(m: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Valor de la matriz series × semanas para cada fila (serie, semana)."""
    long = m.rename_axis(columns="week").stack().rename("v").reset_index()
    for c in C.ID_COLS:
        long[c] = long[c].astype(int)
    key = rows[C.ID_COLS + ["week"]].astype({c: int for c in C.ID_COLS})
    return key.merge(long, on=C.ID_COLS + ["week"], how="left")["v"].to_numpy()


def all_published(df, source: str = "registry"):
    return [Hybrid(df, retrain=True, source=source), Hybrid(df, retrain=False, source=source), Benchmark(df)]

