"""Las tres políticas publicadas, recalculadas fuera del stack (sin MLflow ni Postgres).

- Benchmark: policy.benchmark_order_up_to, tal cual.
- Congelado: el híbrido v1 (train_initial.py) en todos los lotes.
- Sistema: en cada lote, el champion que tenía ese lote. No se repiten los duelos: se toman las
  promociones publicadas (docs/export/v1_p0833/model_events.csv) y se reentrena cada versión con su mismo corte,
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
    from .protocol import PUBLISHED_DIR
    ev = pd.read_csv(PUBLISHED_DIR / "model_events.csv")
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


_COMP: dict = {}


def prophet_components(df, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Componentes de Prophet con lo anterior a `cutoff`. No dependen de la semilla de XGBoost (el ajuste
    de Prophet es una optimización determinista), así que se calculan una vez por corte."""
    key = pd.Timestamp(cutoff)
    if key not in _COMP:
        _COMP[key] = hybrid.fit_prophet_components(df, key)
    return _COMP[key]


def train_version(df, fe, cutoff: pd.Timestamp, feature_fn=None, seed: int | None = None):
    """Prophet + XGBoost media + XGBoost cuantílico con lo anterior a `cutoff` (como promote()).
    Con `seed`, ambos XGBoost usan esa semilla; el cuantílico se entrena con las mismas filas que
    models.fit_quantile (objetivo y3 completo antes del corte)."""
    fx = hybrid.add_prophet_features(fe, prophet_components(df, cutoff))
    if feature_fn is not None:
        fx = feature_fn(fx)
    train = fx[fx["week"] < cutoff]
    if seed is None:
        model = models.fit_xgb(train)
        q_model = models.fit_quantile(fx, cutoff, model.features_, alpha=C.CRITICAL_RATIO)   # las publicadas
    else:
        model = models.fit_xgb(train, {"random_state": seed})
        train_q = fx[fx["week"] <= cutoff - pd.Timedelta(weeks=C.HORIZON)]
        q_model = models.fit_xgb(train_q, {**models.quantile_params(C.CRITICAL_RATIO), "random_state": seed},
                                 model.features_, target="y3")
    return model, q_model, fx


def local_env() -> str:
    """Entorno de entrenamiento: plataforma + versión de XGBoost. En macOS y en Linux salen árboles
    distintos con los mismos datos (cuaderno 05, §3), así que forma parte de la clave de la caché."""
    import platform

    import xgboost
    return f"{platform.system().lower()}-xgb{xgboost.__version__}"


def cache_path(tag: str, cutoff, seed: int | None, env: str | None = None) -> Path:
    s = "" if seed is None else f"_s{seed}"
    return CACHE / f"{tag}_{pd.Timestamp(cutoff).date()}{s}_{env or local_env()}.parquet"


def predict_version(df, fe, cutoff, rows_mask, feature_fn=None, tag: str = "hybrid",
                    seed: int | None = None, env: str | None = None) -> pd.DataFrame:
    """S (cuantílico) y media para las filas de `rows_mask`, con caché en disco. Con `env` distinto del
    local solo se lee de la caché (entrenado en otro entorno, p. ej. la imagen de Airflow)."""
    path = cache_path(tag, cutoff, seed, env)
    if path.exists():
        return pd.read_parquet(path)
    if env not in (None, local_env()):
        raise FileNotFoundError(f"{path.name}: hay que entrenarlo en el entorno {env}")
    t0 = time.perf_counter()
    model, q_model, fx = train_version(df, fe, cutoff, feature_fn, seed)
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
    out = pd.DataFrame({"S": m.predict(x, params={"kind": "q_target_legacy"}), "mean": m.predict(x)}, index=r.index)
    out["seconds"] = 0.0
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out


class Hybrid:
    """El híbrido. `retrain=True` es el sistema (champion de cada lote); `False`, el congelado (v1).
    `source="registry"` usa los modelos registrados en MLflow; `"retrain"`, los reentrena aquí.
    `envs`: versión → entorno en el que se entrenó (por defecto, el local). Producción entrenó v1 en el
    Mac (train_initial.py) y v2-v10 en la imagen de Airflow (Linux)."""

    def __init__(self, df, retrain: bool, source: str = "retrain", feature_fn=None, tag: str = "hybrid",
                 name: str | None = None, seed: int | None = None, envs: dict[int, str] | None = None):
        self.df, self.retrain, self.source, self.feature_fn, self.tag = df, retrain, source, feature_fn, tag
        self.seed, self.envs = seed, envs or {}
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
                pred = predict_version(self.df, fe, cutoffs[v], mask, self.feature_fn, self.tag, self.seed,
                                      self.envs.get(v))
            secs += float(pred["seconds"].iloc[0])
            parts.append(pred.loc[fe.index[mask & fe["week"].isin(weeks)], ["S", "mean"]])
        self.info = {"versions": version_of, "train_seconds": secs}
        return pd.concat(parts).sort_index()


def _season(df, season_end: pd.Timestamp = C.STREAM_START) -> pd.Series:
    """Factores estacionales por semana ISO con el histórico anterior a `season_end` (en policy.py, a
    STREAM_START; en la validación de 2022, a su primera semana, para no mirar después)."""
    hist = df[df["week"] < season_end]
    per_week = hist.groupby("week")["demand_obs"].mean()
    season = per_week.groupby(per_week.index.isocalendar().week.astype(int)).mean()
    return (season / season.mean()).reindex(range(1, 54)).fillna(1.0)


def benchmark_levels(df, weeks, info_lag: int = 1, coverage: int = policy.COVERAGE,
                     season_end: pd.Timestamp = C.STREAM_START, steps: int = 0):
    """Benchmark de VN2 con la última semana de ventas conocida en t - `info_lag` y nivel objetivo de
    `coverage` semanas de previsión. info_lag=1, coverage=4 es policy.benchmark_order_up_to.
    Devuelve (nivel objetivo, previsión media de la semana t) como series × semanas y, con `steps` > 0,
    también la previsión de cada una de las `steps` semanas desde t (lista de matrices)."""
    season = _season(df, season_end)
    iso = lambda ws: season.loc[pd.DatetimeIndex(ws).isocalendar().week.astype(int).values].to_numpy()  # noqa: E731
    all_weeks = sorted(df["week"].unique())
    dem = df.pivot_table(index=C.ID_COLS, columns="week", values="demand_obs", aggfunc="first", observed=True
                         ).reindex(columns=all_weeks)
    deseason = dem / iso(all_weeks)
    S, mean, per_step = {}, {}, [{} for _ in range(steps)]
    for k in weeks:
        last = k - pd.Timedelta(weeks=info_lag)
        past = [w for w in all_weeks if last - pd.Timedelta(weeks=policy.MA_WEEKS - 1) <= w <= last]
        base = deseason[past].mean(axis=1, skipna=True).fillna(0)
        f = iso(pd.date_range(k, periods=max(coverage, steps), freq="7D"))
        S[k] = base * f[:coverage].sum()
        mean[k] = base * f[0]
        for h in range(steps):
            per_step[h][k] = base * f[h]
    out = (pd.DataFrame(S).reindex(columns=weeks).fillna(0.0), pd.DataFrame(mean).reindex(columns=weeks).fillna(0.0))
    if steps:
        return (*out, [pd.DataFrame(d).reindex(columns=weeks).fillna(0.0) for d in per_step])
    return out


class Benchmark:
    """Benchmark de VN2. `info_lag=1`: el publicado (ventas hasta t-1). `info_lag=3`: misma información
    que el híbrido."""
    info: dict = {}

    def __init__(self, df, info_lag: int = 1, name: str | None = None, coverage: int = policy.COVERAGE,
                 season_end: pd.Timestamp = C.STREAM_START):
        self.df, self.info_lag, self.coverage, self.season_end = df, info_lag, coverage, season_end
        self.name = name or ("benchmark" if info_lag == 1 else f"benchmark (t-{info_lag})")
        if coverage != policy.COVERAGE:
            self.name += f" ({coverage} semanas)"

    def target_levels(self, fe, order_weeks) -> pd.DataFrame:
        S, mean = benchmark_levels(self.df, list(order_weeks), self.info_lag, self.coverage, self.season_end)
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

