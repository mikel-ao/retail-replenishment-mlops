"""SHAP: la base más la suma de contribuciones reproduce la predicción del modelo (en escala raw)."""
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from retail import config as C
from retail import explain, models


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({"lag_3": rng.poisson(2, n).astype(float), "ma_13": rng.gamma(2, 1, n),
                      "zero_share_13": rng.uniform(0, 1, n), "p_yhat_ratio": rng.normal(1, .1, n),
                      "DepartmentGroup": pd.Categorical(rng.choice(["a", "b", "c"], n))})
    y = rng.poisson(X["ma_13"] * X["p_yhat_ratio"].clip(0.1))
    return X, y.astype(float)


def _fit(X, y, params):
    m = xgb.XGBRegressor(**{**models.XGB_PARAMS, "n_estimators": 30, "n_jobs": 1, **params})
    m.fit(X, y)
    m.features_ = list(X.columns)
    return m


QUANTILE = {k: v for k, v in models.quantile_params(C.QUANTILE_ALPHA).items() if k not in ("n_estimators", "n_jobs")}


@pytest.mark.parametrize("params", [{}, QUANTILE], ids=["tweedie", "cuantil"])
def test_shap_reproduces_raw_prediction(data, params):
    """Mismos hiperparámetros que fit_xgb y fit_quantile (con menos árboles, para que sea rápido)."""
    X, y = data
    m = _fit(X, y, params)
    rows = X.head(20)
    c, base = explain.contribs(m, rows)
    raw = m.predict(rows, output_margin=True)
    np.testing.assert_allclose(c.sum(axis=1) + base, raw, atol=1e-4)
    if m.get_params()["objective"] == "reg:tweedie":           # Tweedie: escala log → exp da la demanda
        np.testing.assert_allclose(np.exp(c.sum(axis=1) + base), m.predict(rows), rtol=1e-4)


def test_families_cover_all_model_features():
    from retail.config import HIERARCHY
    cols = ["lag_3", "lag_52", "ma_4", "std_8", "zero_share_13", "oos_share_13", "p_yearly", "weekofyear",
            "month", "is_christmas", "is_christmas_prev", "age_weeks", *HIERARCHY]
    assert "Otras" not in {explain.family(c) for c in cols}
    imp = explain.family_importance(pd.DataFrame(np.ones((3, len(cols))), columns=cols))
    assert abs(imp["share"].sum() - 1) < 1e-9
