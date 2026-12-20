"""Protocolo de la comparativa de modelos (experiments/zoo): sin dependencias pesadas.

- El contexto de cada previsión acaba en t-3 y no contiene semanas posteriores.
- Las semanas sin stock llegan al modelo como NaN, no como cero.
- La agregación del percentil 0,83 de 3 semanas da una cobertura razonable en un caso sintético,
  y la suma de cuantiles la sobreestima.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.zoo import protocol as P  # noqa: E402


def _toy_fe(n_weeks: int = 20) -> pd.DataFrame:
    weeks = pd.date_range("2023-01-02", periods=n_weeks, freq="7D")
    rows = []
    for store, product in [(0, 1), (0, 2)]:
        for i, w in enumerate(weeks):
            in_stock = not (product == 2 and i == 14)
            rows.append({"Store": store, "Product": product, "week": w,
                         "demand_obs": float(i) if in_stock else np.nan})
    return pd.DataFrame(rows)


def test_horizons_and_context_end():
    t = pd.Timestamp("2023-05-01")
    assert P.HORIZONS == (3, 4, 5)
    assert P.context_end(t) == t - pd.Timedelta(weeks=3)
    # Los horizontes 3, 4 y 5 desde el final del contexto son justo las semanas que cubre S_t
    assert [P.context_end(t) + pd.Timedelta(weeks=h) for h in P.HORIZONS] == P.target_weeks(t)


def test_context_panel_ends_at_t_minus_3_and_keeps_nan():
    fe = _toy_fe()
    t = pd.Timestamp("2023-05-01")              # semana 17 → contexto hasta la semana 14
    m = P.context_panel(fe, t)
    assert m.columns.max() == t - pd.Timedelta(weeks=3)
    assert (m.columns <= P.context_end(t)).all()
    assert np.isnan(m.loc[(0, 2), m.columns.max()])      # rotura → desconocida, no cero
    assert m.loc[(0, 1), m.columns.max()] == 14.0


def test_check_context_detects_leak():
    t = pd.Timestamp("2023-05-01")
    P.check_context(t, t - pd.Timedelta(weeks=3))
    with pytest.raises(AssertionError):
        P.check_context(t, t - pd.Timedelta(weeks=2))


def test_three_week_quantile_coverage_synthetic():
    """Demanda semanal Poisson(4) independiente: el método por muestreo cubre ≈ 83 % y la suma de
    cuantiles por paso cubre de más."""
    rng = np.random.default_rng(1)
    n, lam = 4000, 4.0
    levels = np.linspace(0.01, 0.99, 99)
    from scipy.stats import poisson
    qv = np.broadcast_to(poisson.ppf(levels, lam), (1, 3, len(levels))).astype(float)
    y3 = rng.poisson(lam, size=(n, 3)).sum(axis=1)

    s_samp = P.quantile_of_sum_from_samples(P.samples_from_quantiles(qv, levels, n=20000))[0]
    s_sum = P.sum_of_quantiles(qv, levels)[0]

    cov_samp, cov_sum = P.coverage(y3, np.full(n, s_samp)), P.coverage(y3, np.full(n, s_sum))
    assert 0.75 <= cov_samp <= 0.92, cov_samp
    assert s_sum > s_samp and cov_sum > cov_samp


def test_reproduction_check_is_per_policy_and_exact_to_the_cent():
    """El chequeo de reproducción no confunde ruido de coma flotante con un descuadre, y dice qué
    política falla."""
    from experiments.zoo import harness
    pub = harness.published_costs()
    res = pub.stack().rename("cost").reset_index().rename(columns={"policy": "model"})
    res.loc[res["model"] == "benchmark", "cost"] += 1e-13                     # ruido: cuadra
    ok = harness.check_reproduction(res, {p: p for p in pub.columns})
    assert ok.attrs["ok"] and ok.attrs["max_abs_diff"]["benchmark"] == 0
    res.loc[(res["model"] == "sistema") & (res["batch"] == 14), "cost"] += 0.2   # una unidad de stock
    bad = harness.check_reproduction(res, {p: p for p in pub.columns})
    assert not bad.attrs["ok"]
    assert bad.attrs["ok_by_policy"] == {"benchmark": True, "congelado": True, "sistema": False}
    assert bad.attrs["bad_batches"]["sistema"] == [14]
