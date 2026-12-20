"""Protocolo de la comparativa de modelos (experiments/zoo): sin dependencias pesadas.

- El contexto de cada previsión acaba en t-1 (regla de VN2), o en t-3 en la referencia publicada, y no
  contiene semanas posteriores.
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


@pytest.mark.parametrize("lag, hs", [(1, (1, 2, 3)), (3, (3, 4, 5))])
def test_horizons_and_context_end(lag, hs):
    t = pd.Timestamp("2023-05-01")
    assert P.horizons(lag) == hs
    assert P.context_end(t, lag) == t - pd.Timedelta(weeks=lag)
    # Los horizontes desde el final del contexto son justo las semanas que cubre S_t (t, t+1, t+2)
    assert [P.context_end(t, lag) + pd.Timedelta(weeks=h) for h in hs] == P.target_weeks(t)
    assert P.HORIZONS == (1, 2, 3)          # la comparación principal usa la regla de VN2


@pytest.mark.parametrize("lag", [1, 3])
def test_context_panel_ends_at_t_minus_lag_and_keeps_nan(lag):
    fe = _toy_fe()
    t = pd.Timestamp("2023-05-01") - pd.Timedelta(weeks=3 - lag)   # el contexto acaba en la semana 14
    m = P.context_panel(fe, t, lag=lag)
    assert m.columns.max() == t - pd.Timedelta(weeks=lag)
    assert (m.columns <= P.context_end(t, lag)).all()
    assert np.isnan(m.loc[(0, 2), m.columns.max()])      # rotura → desconocida, no cero
    assert m.loc[(0, 1), m.columns.max()] == 14.0


def test_check_context_detects_leak():
    t = pd.Timestamp("2023-05-01")
    P.check_context(t, t - pd.Timedelta(weeks=1))
    with pytest.raises(AssertionError):
        P.check_context(t, t)
    P.check_context(t, t - pd.Timedelta(weeks=3), lag=3)
    with pytest.raises(AssertionError):
        P.check_context(t, t - pd.Timedelta(weeks=2), lag=3)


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


def test_information_lag_shifts_features_and_restores_globals():
    """Con retardo 1, lag_1 de la fila t es la demanda de t-1 y ma_4 la media de t-4..t-1; al salir,
    el módulo de producción vuelve a MIN_LAG = 3."""
    from experiments.zoo import lagged

    from retail import features
    from retail.config import HIERARCHY
    weeks = pd.date_range("2023-01-02", periods=30, freq="7D")
    df = pd.DataFrame({"Store": 0, "Product": 1, "week": weeks, "sales": np.arange(30.0),
                       "in_stock": pd.array([True] * 30, dtype="boolean"), **{h: 1 for h in HIERARCHY}})
    df["demand_obs"] = df["sales"]
    f1 = lagged.build_features(df, 1).set_index("week")
    t = weeks[20]
    assert f1.loc[t, "lag_1"] == 19 and f1.loc[t, "ma_4"] == np.mean([16, 17, 18, 19])
    assert features.MIN_LAG == 3 and features.LAGS[0] == 3
    f3 = lagged.build_features(df, 3).set_index("week")
    pd.testing.assert_frame_equal(f3, features.build_features(df).set_index("week"))


def test_dwell_fifo_by_hand():
    """3 unidades en estantería (ya pasaron un final de semana), sin pedidos y demanda 1, 1, 0, 1:
    se venden tras 1, 2 y 4 finales de semana → W = 7/3; el almacenaje total es el stock final sumado."""
    from experiments.zoo import validation as V
    weeks = pd.date_range("2024-01-01", periods=4, freq="7D")
    demand = pd.DataFrame([[1, 1, 0, 1]], columns=weeks, dtype=float)
    played = V.Played(weekly=None, demand=demand, target=demand * 0,
                      state={"E": np.array([3.0]), "T1": np.array([0.0]), "T2": np.array([0.0])})
    d = V.dwell(played)
    assert np.isclose(d["W"], 7 / 3) and d["censored_share"] == 0
    assert d["held_unit_weeks"] == 2 + 1 + 1 + 0
    assert np.isclose(V.multiperiod_ratio(1.0), 1 / 1.2) and np.isclose(V.multiperiod_ratio(2.0), 1 / 1.4)


def test_weeks_since_peak_uses_only_data_up_to_t_minus_1():
    """Cambiar la demanda de la semana t o posteriores no cambia la variable de la fila t; cambiar t-1, sí
    puede. Y en una temporada sintética cuenta las semanas desde el máximo."""
    from experiments.zoo import peak
    weeks = pd.date_range("2023-01-02", periods=40, freq="7D")
    demand = np.r_[np.full(20, 10.0), [30, 60, 90, 60, 30], np.full(15, 10.0)]      # pico en la semana 22
    df = pd.DataFrame({"DepartmentGroup": 1, "Store": 0, "Product": 1, "week": weeks, "sales": demand,
                       "demand_obs": demand})
    base = peak.group_weeks_since_peak(df).set_index("week")[peak.NAME]
    t = weeks[30]
    later = df.copy()
    later.loc[later["week"] >= t, ["sales", "demand_obs"]] = 1000.0
    assert peak.group_weeks_since_peak(later).set_index("week")[peak.NAME][t] == base[t]
    # Media de 3 semanas con máximo en la semana 23 (60+90+60); en la fila 30 el contexto acaba en la 29
    assert base[t] == 29 - 23


def test_kumo_windows_context_mask_and_target():
    """Kumo (fase 4): contexto hasta t-1 rellenado a la izquierda; roturas y relleno como NaN con máscara 0
    (nunca como cero observado); objetivo = demanda de t, t+1 y t+2. No necesita torch ni Kumo."""
    from experiments.zoo import kumo
    fe = _toy_fe()
    mat = kumo.demand_matrix(fe)
    t = pd.Timestamp("2023-04-24")                       # semana 16: contexto 0..15, objetivo 16..18
    X, M, Y, keys = kumo.windows(mat, [t], seq_len=32)
    i = keys.index((0, 2, t))
    gap = 16 + 14                                        # la rotura de la semana 14
    assert X.shape == (2, 32) and M[i, -1] == 1 and X[i, -1] == 15.0
    assert M[i, :16].sum() == 0 and np.isnan(X[i, :16]).all()     # relleno a la izquierda
    assert M[i, gap] == 0 and np.isnan(X[i, gap])                  # rotura: NaN y máscara 0, no un 0
    assert list(Y[i]) == [16.0, 17.0, 18.0]
    assert kumo.training_origins(mat, t)[-1] == t - pd.Timedelta(weeks=3)


def test_kumo_windows_has_no_nan_outside_the_mask():
    """La salida de windows no tiene NaN fuera de la máscara: X es NaN exactamente donde M = 0, M y las
    claves no tienen NaN, y en Y solo hay NaN en semanas sin stock. Así ningún NaN llega al modelo como dato
    observado (MOMENT pasa a 0, la media de la serie, los puntos con máscara 0 después de normalizar)."""
    from experiments.zoo import kumo
    fe = _toy_fe()
    mat = kumo.demand_matrix(fe)
    origins = [pd.Timestamp("2023-04-03"), pd.Timestamp("2023-04-24"), pd.Timestamp("2023-05-01")]
    X, M, Y, keys = kumo.windows(mat, origins, seq_len=32)
    assert not np.isnan(M).any() and set(np.unique(M)) <= {0.0, 1.0}
    assert np.array_equal(np.isnan(X), M == 0)                     # NaN solo (y siempre) donde M = 0
    assert not np.isnan(X[M == 1]).any()
    assert all(pd.notna(k).all() for k in map(np.asarray, keys))
    stockout = fe.set_index(["Store", "Product", "week"])["demand_obs"].isna()
    for (s, p, t), y in zip(keys, Y, strict=True):
        weeks = [t + pd.Timedelta(weeks=h) for h in range(3)]
        assert all(np.isnan(v) == bool(stockout.get((s, p, w), False)) for v, w in zip(y, weeks, strict=True))


def test_kumo_masked_mse_with_partial_nan_target_is_finite():
    """La pérdida de la cabeza excluye las semanas sin stock (Y = NaN): con una Y parcialmente NaN, la pérdida
    y su gradiente son finitos e iguales al MSE de las semanas observadas. Se salta si no hay torch (CI)."""
    torch = pytest.importorskip("torch")
    from experiments.zoo import kumo
    out = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    y = torch.tensor([[1.5, float("nan"), 2.0], [float("nan"), float("nan"), 7.0]])
    loss = kumo.masked_mse(out, y)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(out.grad).all()
    assert np.isclose(float(loss.detach()), np.mean([0.5 ** 2, 1.0 ** 2, 1.0 ** 2]))
    assert out.grad[0, 1] == 0 and out.grad[1, 0] == 0          # las semanas sin stock no reciben gradiente


def test_kumo_forecast_table_uses_benchmark_fallback_and_counts():
    """Ventanas que pueden dar NaN: sin datos (primera semana de la serie) y sin ningún parche de 8 semanas
    completo; y previsiones no finitas. Todas llevan la previsión del benchmark como respaldo y se cuentan;
    la tabla final no tiene NaN. Con un modelo falso: no necesita torch ni Kumo."""
    from experiments.zoo import kumo
    weeks = pd.date_range("2023-01-02", periods=20, freq="7D")
    t = weeks[18]
    rows = [(0, 1, w, 5.0) for w in weeks]                               # A: 18 semanas de historia
    rows += [(0, 2, w, 3.0) for w in weeks[15:]]                         # B: 3 semanas → sin parche completo
    rows += [(0, 3, w, 2.0) for w in weeks[18:]]                         # C: empieza en t → sin datos
    fe = pd.DataFrame(rows, columns=["Store", "Product", "week", "demand_obs"])
    mat = kumo.demand_matrix(fe)
    fallback = pd.DataFrame({"Store": 0, "Product": [1, 2, 3], "week": t, "f1": 9.0, "f2": 9.0, "f3": 9.0})

    class FakeHead:
        cfg = kumo.KumoConfig(seq_len=32)

        def __init__(self, value):
            self.value = value

        def predict(self, X, M):
            return np.full((len(X), 3), self.value, np.float32)

    tab, counts = kumo.forecast_table(FakeHead(1.0), mat, [t], fe, fallback, log=lambda *_: None)
    tab = tab.set_index("Product")
    assert counts == {"filas": 3, "sin datos (máscara entera a 0)": 1, "sin parche completo": 1,
                      "previsión no finita": 0, "con el benchmark como respaldo": 2}
    assert tab.loc[1, "fuente"] == "kumo" and tab.loc[1, "f1"] == 1.0
    assert (tab.loc[[2, 3], "fuente"] == "benchmark").all() and (tab.loc[[2, 3], "f1"] == 9.0).all()
    assert not tab[["f1", "f2", "f3"]].isna().any().any()
    tab2, counts2 = kumo.forecast_table(FakeHead(np.nan), mat, [t], fe, fallback, log=lambda *_: None)
    assert counts2["previsión no finita"] == 1 and counts2["con el benchmark como respaldo"] == 3
    assert not tab2[["f1", "f2", "f3"]].isna().any().any()
    # Entrenamiento: kumo.risky marca la ventana sin parche completo
    X, M, _, keys = kumo.windows(mat, [t], seq_len=32, with_target=False)
    assert dict(zip([k[1] for k in keys], kumo.risky(M), strict=True)) == {1: False, 2: True}
