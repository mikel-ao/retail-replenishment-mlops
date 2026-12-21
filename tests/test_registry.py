"""Percentil del nivel objetivo: se entrena con el que se pide, se guarda con el modelo y la API lo lee."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from retail import config as C
from retail import models, registry


def test_quantile_alpha_is_an_explicit_argument():
    assert models.quantile_params(0.65)["quantile_alpha"] == 0.65
    assert C.QUANTILE_ALPHA == 0.65 and round(C.CRITICAL_RATIO, 3) == 0.833
    with pytest.raises(TypeError):
        models.fit_quantile(pd.DataFrame(), pd.Timestamp("2023-01-02"))      # sin alpha: error, no un valor oculto


def test_fit_quantile_trains_with_the_given_alpha():
    weeks = pd.date_range("2022-01-03", periods=30, freq="7D")
    fx = pd.DataFrame({"week": weeks, "x": np.arange(30.0), "y3": np.arange(30.0) * 2})
    m = models.fit_quantile(fx, weeks[-1], ["x"], alpha=0.4)
    assert m.get_params()["quantile_alpha"] == 0.4


def _context(tmp_path, meta, with_q=True):
    m = xgb.XGBRegressor(n_estimators=2).fit(pd.DataFrame({"x": [0.0, 1.0]}), [0.0, 1.0])
    m.save_model(tmp_path / "xgb.json")
    arts = {"xgb": str(tmp_path / "xgb.json")}
    if with_q:
        arts["xgb_q"] = arts["xgb"]
    pd.DataFrame({"week": ["2023-01-02"]}).to_csv(tmp_path / "comp.csv", index=False)
    (tmp_path / "meta.json").write_text(json.dumps({"features": ["x"], "categories": {}, **meta}))
    return SimpleNamespace(artifacts={**arts, "prophet_components": str(tmp_path / "comp.csv"),
                                      "meta": str(tmp_path / "meta.json")})


@pytest.mark.parametrize("meta, expected, legacy", [({"quantile_alpha": 0.65}, 0.65, False),
                                                     ({}, C.CRITICAL_RATIO, True)],
                         ids=["guardado", "versión anterior (v1-v10)"])
def test_quantile_alpha_read_from_meta(tmp_path, meta, expected, legacy):
    m = registry.HybridDemandModel()
    m.load_context(_context(tmp_path, meta))
    assert m.quantile_alpha == expected and m.legacy is legacy


def test_legacy_version_refuses_q_target(tmp_path):
    """Una versión sin quantile_alpha no puede dar el nivel objetivo con kind="q_target" (ni la media)."""
    m = registry.HybridDemandModel()
    m.load_context(_context(tmp_path, {}))
    with pytest.raises(ValueError, match="sin quantile_alpha"):
        m.predict(None, pd.DataFrame({"week": ["2023-01-02"], "x": [1.0]}), params={"kind": "q_target"})


def test_new_version_refuses_legacy_kind(tmp_path):
    m = registry.HybridDemandModel()
    m.load_context(_context(tmp_path, {"quantile_alpha": 0.65}))
    with pytest.raises(ValueError, match="solo para versiones sin"):
        m.predict(None, pd.DataFrame({"week": ["2023-01-02"], "x": [1.0]}), params={"kind": "q_target_legacy"})


def test_unknown_kind_is_an_error():
    """Un nombre antiguo («q83») no puede devolver la media sin avisar."""
    m = registry.HybridDemandModel()
    m.legacy = False
    for kind in ("q83", "q65"):
        with pytest.raises(ValueError, match="no existe"):
            m.predict(None, pd.DataFrame(), params={"kind": kind})
