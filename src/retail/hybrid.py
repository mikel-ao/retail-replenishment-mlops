"""Híbrido Prophet + XGBoost (en la línea de Elorza, Segura y Castellano, Applied Economics, 2026).

Prophet se ajusta sobre la demanda agregada por grupo (corregida de roturas), donde las curvas son
continuas. Sus componentes, que dependen solo de la fecha, entran como variables del XGBoost global
por serie. Así XGBoost recibe la estacionalidad anual colocada por fecha y la tendencia del grupo.
"""
import logging

import pandas as pd

from .config import MIN_LAG
from .data import aggregate_demand
from .models import fit_xgb, predict_xgb

# Prophet avisa en cada ajuste de que hay menos de 2 años de historia: lo sabemos y lo tratamos en el cuaderno 03
logging.getLogger("cmdstanpy").disabled = True
logging.getLogger("prophet").setLevel(logging.ERROR)

LEVEL = "DepartmentGroup"
PROPHET_PARAMS = dict(
    yearly_seasonality=10,
    weekly_seasonality=False,
    daily_seasonality=False,
    seasonality_mode="multiplicative",
    changepoint_prior_scale=0.05,
)
PROPHET_FEATURES = ["p_yhat_ratio", "p_yearly", "p_trend_growth"]


def fit_prophet_components(df: pd.DataFrame, cutoff: pd.Timestamp, level: str = LEVEL,
                           params: dict | None = None, horizon_weeks: int = 52) -> pd.DataFrame:
    """Ajusta un Prophet por grupo con las semanas anteriores a `cutoff` y devuelve sus componentes
    para todas las semanas de `df` y, como mínimo, `horizon_weeks` semanas después de `cutoff`
    (para poder prever más allá de los datos, como en producción)."""
    from prophet import Prophet  # solo al entrenar: la API no necesita Prophet
    agg = aggregate_demand(df, level)
    last = max(df["week"].max(), cutoff + pd.Timedelta(weeks=horizon_weeks))
    weeks = pd.DataFrame({"ds": pd.date_range(df["week"].min(), last, freq="7D")})
    out = []
    for g, d in agg.groupby(level):
        hist = d[d["week"] < cutoff].rename(columns={"week": "ds", "demand": "y"})[["ds", "y"]].dropna()
        m = Prophet(**{**PROPHET_PARAMS, **(params or {})})
        m.fit(hist)
        fc = m.predict(weeks)[["ds", "yhat", "trend", "yearly"]]
        fc[level] = g
        out.append(fc)
    comp = pd.concat(out).rename(columns={"ds": "week"})
    comp["yhat"] = comp["yhat"].clip(lower=1e-6)
    return comp


def add_prophet_features(fe: pd.DataFrame, comp: pd.DataFrame, level: str = LEVEL) -> pd.DataFrame:
    """Convierte los componentes del grupo en variables sin escala, válidas para cualquier serie.

    - p_yhat_ratio: demanda prevista del grupo esta semana / su media en la ventana de ma_13
      (semanas t-15 a t-3). Es el factor que corrige la media móvil por estacionalidad y tendencia.
    - p_yearly: efecto anual multiplicativo de esta semana (0,3 = +30 %).
    - p_trend_growth: tendencia de esta semana / tendencia de hace 3 semanas.
    """
    comp = comp.sort_values([level, "week"]).copy()
    g = comp.groupby(level, sort=False)
    ref = g["yhat"].transform(lambda s: s.shift(MIN_LAG).rolling(13, min_periods=1).mean())
    comp["p_yhat_ratio"] = comp["yhat"] / ref
    comp["p_yearly"] = comp["yearly"]
    comp["p_trend_growth"] = comp["trend"] / g["trend"].shift(MIN_LAG)
    cols = [level, "week"] + PROPHET_FEATURES
    key = comp[cols].copy()
    key[level] = key[level].astype(fe[level].dtype)
    out = fe.drop(columns=[c for c in PROPHET_FEATURES if c in fe]).merge(key, on=[level, "week"], how="left")
    out.index = fe.index
    return out


def hybrid_backtest_fn(xgb_params: dict | None = None, prophet_params: dict | None = None,
                       features: list[str] | None = None):
    """Para backtest.run: Prophet y XGBoost se entrenan solo con lo anterior a `start`."""
    def f(fe: pd.DataFrame, start: pd.Timestamp) -> pd.Series:
        comp = fit_prophet_components(fe, start, params=prophet_params)
        fx = add_prophet_features(fe, comp)
        model = fit_xgb(fx[fx["week"] < start], xgb_params, features)
        return predict_xgb(model, fx)
    return f
