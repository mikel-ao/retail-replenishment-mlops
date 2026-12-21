"""Fase 1: modelos clásicos para demanda intermitente (Nixtla statsforecast).

Para cada semana de pedido t se ajusta cada modelo con el contexto hasta t-1 (regla de VN2) y se prevén
las semanas t, t+1 y t+2 (horizontes 1, 2 y 3). Se reajusta cada semana, que es su uso normal.

**Demanda censurada.** statsforecast no admite valores ausentes. Las semanas sin stock se imputan con la
media de las 8 últimas semanas con stock *anteriores* (solo pasado, sin mirar después de la semana
imputada); si no hay ninguna, con la venta de esa semana (cota inferior). Rellenar con la venta tal cual
trataría la rotura como demanda baja: el cuaderno compara las dos opciones.

**Percentil.** Croston, TSB y la estacional ingenua solo dan una previsión puntual, y los intervalos de
ETS suponen errores normales, que no valen para series con muchos ceros. Se usan residuos empíricos
recientes (conformal con ventana móvil), escalados por la demanda media de cada serie:

    s_t = máx(media de la demanda observada en t-13 … t-1, 0,1)          (escala semanal)
    r   = (real − previsto) / s_t,  agrupado en todas las series
    S_t = máx(0, F3_t + s_t · c_p),   F3_t = f_1 + f_2 + f_3

donde c_p sale de los residuos de las 26 semanas de pedido más recientes cuya demanda de 3 semanas ya
se conoce al pedir (t' ≤ t-3). Tres formas de llegar al percentil de la suma de 3 semanas:
  (a) muestreo: c_p = percentil p de r_1 + r_2 + r_3 con residuos por paso muestreados independientes;
  (b) suma de cuantiles por paso: c_p = q_p(r_1) + q_p(r_2) + q_p(r_3) (cota superior, comonotonía);
  (c) directo: c_p = q_p((y3 − F3) / s_t), residuos de la suma de 3 semanas.
El método se elige por calibración en la validación de 2022 (cobertura de y3 ≤ S con p = 0,83).
"""
import time
import warnings

import numpy as np
import pandas as pd

from retail import config as C

from .protocol import CONTEXT_LAG, context_panel

IMPUTE_WEEKS = 8
SCALE_WEEKS = 13
SCALE_FLOOR = 0.1
CAL_WEEKS = 26            # ventana de residuos (semanas de pedido)
N_SAMPLES = 20000         # muestreo del método (a); semilla fija


def impute(fe: pd.DataFrame) -> pd.Series:
    """Demanda para los modelos sin valores ausentes: la observada, y en roturas la media de las 8
    semanas con stock anteriores (solo pasado). Si no hay ninguna, la venta de esa semana."""
    g = fe.groupby(C.ID_COLS, sort=False, observed=True)["demand_obs"]
    past = g.transform(lambda s: s.shift(1).rolling(IMPUTE_WEEKS * 4, min_periods=1).apply(
        lambda x: np.nanmean(x[~np.isnan(x)][-IMPUTE_WEEKS:]) if (~np.isnan(x)).any() else np.nan, raw=True))
    return fe["demand_obs"].fillna(past).fillna(fe["sales"])


def weekly_scale(fe: pd.DataFrame, lag: int = CONTEXT_LAG) -> pd.Series:
    """s_t: media de la demanda observada en las 13 semanas hasta t-lag (mínimo 0,1)."""
    g = fe.groupby(C.ID_COLS, sort=False, observed=True)["demand_obs"]
    return g.transform(lambda s: s.shift(lag).rolling(SCALE_WEEKS, min_periods=1).mean()).fillna(0).clip(
        lower=SCALE_FLOOR)


def make_models(name: str):
    from statsforecast.models import TSB, AutoETS, CrostonSBA, SeasonalNaive
    return {
        "croston_sba": CrostonSBA(),
        "tsb": TSB(alpha_d=0.1, alpha_p=0.1),     # el mismo suavizado que CrostonSBA (0,1), sin ajustar
        "ets": AutoETS(season_length=52),
        "seasonal_naive": SeasonalNaive(season_length=52),
    }[name]


def forecast_origins(fe: pd.DataFrame, name: str, origins, value: str = "demand_imp",
                     lag: int = CONTEXT_LAG, log=print) -> pd.DataFrame:
    """Previsiones de las 3 semanas que cubre cada pedido, con el contexto hasta t-lag.
    Devuelve Store, Product, week (= t), f1, f2, f3 y el tiempo de cada origen."""
    from statsforecast import StatsForecast
    from statsforecast.models import Naive
    warnings.filterwarnings("ignore", module="statsforecast")
    out = []
    for t in origins:
        t0 = time.perf_counter()
        ctx = context_panel(fe, t, value=value, lag=lag)          # comprueba que no pasa de t-lag
        long = ctx.stack(future_stack=True).dropna().rename("y").reset_index()
        long["unique_id"] = long["Store"].astype(str) + "_" + long["Product"].astype(str)
        long = long.rename(columns={"week": "ds"})[["unique_id", "ds", "y"]]
        sf = StatsForecast(models=[make_models(name)], freq="7D", n_jobs=-1 if name == "ets" else 1,
                           fallback_model=Naive())
        h = lag + C.HORIZON - 1                                   # con t-1: 3 pasos; con t-3: 5
        fc = sf.forecast(df=long, h=h)
        col = [c for c in fc.columns if c not in ("unique_id", "ds")][0]
        fc["step"] = fc.groupby("unique_id").cumcount() + 1
        fc = fc[fc["step"] >= lag].pivot(index="unique_id", columns="step", values=col)
        fc.columns = [f"f{k - lag + 1}" for k in fc.columns]
        # Sin dato un año antes (series de menos de 52 semanas), la estacional ingenua da NaN: como en
        # baselines.seasonal_naive, se usa la media de las 13 últimas semanas del contexto.
        ma13 = long.groupby("unique_id")["y"].apply(lambda y: y.tail(13).mean()).reindex(fc.index)
        for c in fc.columns:
            fc[c] = fc[c].fillna(ma13)
        ids = fc.index.str.split("_", expand=True)
        fc = fc.reset_index(drop=True).assign(Store=[int(a) for a, _ in ids], Product=[int(b) for _, b in ids],
                                              week=pd.Timestamp(t))
        assert fc[["f1", "f2", "f3"]].notna().all().all()
        fc["seconds"] = time.perf_counter() - t0
        out.append(fc)
        log(f"  {name} {pd.Timestamp(t).date()}: {len(fc)} series, {fc['seconds'].iloc[0]:.1f} s")
    res = pd.concat(out, ignore_index=True)
    res[["f1", "f2", "f3"]] = res[["f1", "f2", "f3"]].clip(lower=0)
    return res


def attach(fc: pd.DataFrame, fe: pd.DataFrame, lag: int = CONTEXT_LAG) -> pd.DataFrame:
    """Une las previsiones a las filas de fe (índice de fe) con la demanda real de t, t+1, t+2."""
    key = fe[C.ID_COLS + ["week"]].astype({c: int for c in C.ID_COLS})
    m = key.reset_index().merge(fc, on=C.ID_COLS + ["week"], how="inner").set_index("index")
    g = fe.groupby(C.ID_COLS, sort=False, observed=True)["demand_obs"]
    real = pd.DataFrame({"d1": fe["demand_obs"], "d2": g.shift(-1), "d3": g.shift(-2), "y3": fe["y3"],
                         "scale": weekly_scale(fe, lag)})
    return m.join(real)


def offsets(a: pd.DataFrame, order_weeks, levels, lag: int = CONTEXT_LAG) -> dict[str, pd.DataFrame]:
    """c_p por semana de pedido y método, con los residuos de las CAL_WEEKS semanas de pedido anteriores
    cuyo y3 ya se conoce al pedir (t' ≤ t - lag - 2)."""
    a = a.copy()
    F3 = a[["f1", "f2", "f3"]].sum(axis=1)
    a["R"] = (a["y3"] - F3) / a["scale"]
    for h in (1, 2, 3):
        a[f"r{h}"] = (a[f"d{h}"] - a[f"f{h}"]) / a["scale"]
    rng = np.random.default_rng(0)
    out = {m: {} for m in "abc"}
    for t in order_weeks:
        last = pd.Timestamp(t) - pd.Timedelta(weeks=lag + C.HORIZON - 1)
        win = a[a["week"].between(last - pd.Timedelta(weeks=CAL_WEEKS - 1), last)]
        if win.empty:
            continue
        r = [win[f"r{h}"].dropna().to_numpy() for h in (1, 2, 3)]
        draws = sum(rng.choice(x, N_SAMPLES) for x in r)
        out["a"][t] = {p: np.quantile(draws, p) for p in levels}
        out["b"][t] = {p: sum(np.quantile(x, p) for x in r) for p in levels}
        out["c"][t] = {p: np.quantile(win["R"].dropna(), p) for p in levels}
    return {m: pd.DataFrame(v).T for m, v in out.items()}


def target_levels(a: pd.DataFrame, offs: pd.DataFrame, p: float) -> pd.Series:
    """S_t = máx(0, F3 + s_t · c_p) por fila."""
    c = a["week"].map(offs[p])
    return (a[["f1", "f2", "f3"]].sum(axis=1) + a["scale"] * c).clip(lower=0)

