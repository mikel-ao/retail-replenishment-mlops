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


def fit_xgb(train: pd.DataFrame, params: dict | None = None, features: list[str] | None = None):
    """Entrena con las filas con demanda observada (semanas con stock)."""
    features = features or feature_columns(train)
    tr = train[train["demand_obs"].notna()]
    model = xgb.XGBRegressor(**{**XGB_PARAMS, **(params or {})})
    model.fit(tr[features], tr["demand_obs"])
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
