"""Modelo global XGBoost para la demanda semanal de todas las series."""
import pandas as pd
import xgboost as xgb

from .features import feature_columns

XGB_PARAMS = dict(
    objective="reg:tweedie",
    tweedie_variance_power=1.3,
    n_estimators=600,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=1,
    random_state=42,
    n_jobs=-1,
)


def fit_xgb(train: pd.DataFrame, params: dict | None = None, features: list[str] | None = None,
            target: str = "demand_obs"):
    """Entrena con las filas con el objetivo observado (semanas con stock)."""
    features = features or feature_columns(train)
    tr = train[train[target].notna()]
    model = xgb.XGBRegressor(**{**XGB_PARAMS, **(params or {})})
    model.fit(tr[features], tr[target])
    model.features_ = features
    return model


def predict_xgb(model, df: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(df[model.features_]), index=df.index).clip(lower=0)


def xgb_backtest_fn(params: dict | None = None, features: list[str] | None = None):
    """Función para backtest.run: entrena con todo lo anterior a `start` y predice todas las filas."""
    def f(df: pd.DataFrame, start: pd.Timestamp) -> pd.Series:
        model = fit_xgb(df[df["week"] < start], params, features)
        return predict_xgb(model, df)
    return f


def quantile_params(alpha: float) -> dict:
    """XGBoost cuantílico (pérdida pinball) en el percentil `alpha`. En producción, config.QUANTILE_ALPHA;
    config.CRITICAL_RATIO (≈ 0,833) para repetir las versiones publicadas."""
    p = {k: v for k, v in XGB_PARAMS.items() if k != "tweedie_variance_power"}
    return {**p, "objective": "reg:quantileerror", "quantile_alpha": alpha}


def fit_quantile(fx: pd.DataFrame, cutoff: pd.Timestamp, features: list[str] | None = None, *, alpha: float):
    """Percentil `alpha` de la demanda de las 3 semanas siguientes (el nivel objetivo). Solo filas cuyo
    objetivo completo (t, t+1, t+2) es anterior a `cutoff`: si no, el modelo vería ventas del futuro.
    El percentil queda en el modelo (`get_params()["quantile_alpha"]`) y registry.log_hybrid lo registra."""
    from .config import HORIZON
    train = fx[fx["week"] <= cutoff - pd.Timedelta(weeks=HORIZON)]
    return fit_xgb(train, quantile_params(alpha), features, target="y3")
