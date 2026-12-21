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


def _kumo_toy():
    """Tres series en la semana de pedido t: A con 18 semanas de historia, B con 3 (sin parche completo) y
    C que empieza en t (sin datos); y la previsión del benchmark de respaldo (9 en todo)."""
    from experiments.zoo import kumo
    weeks = pd.date_range("2023-01-02", periods=20, freq="7D")
    t = weeks[18]
    rows = [(0, 1, w, 5.0) for w in weeks]
    rows += [(0, 2, w, 3.0) for w in weeks[15:]]
    rows += [(0, 3, w, 2.0) for w in weeks[18:]]
    fe = pd.DataFrame(rows, columns=["Store", "Product", "week", "demand_obs"])
    fallback = pd.DataFrame({"Store": 0, "Product": [1, 2, 3], "week": t, "f1": 9.0, "f2": 9.0, "f3": 9.0})
    return kumo, fe, kumo.demand_matrix(fe), t, fallback


class _FakeHead:
    """Modelo falso: previsión `value`, o NaN si la ventana tiene menos de `min_obs` puntos observados (para
    simular ventanas sin parche completo que dan, o no, previsiones finitas)."""

    def __init__(self, value=1.0, min_obs=0, include=False):
        from experiments.zoo import kumo
        self.cfg = kumo.KumoConfig(seq_len=32, include_no_full_patch=include)
        self.value, self.min_obs = value, min_obs

    def predict(self, X, M):
        out = np.full((len(X), 3), self.value, np.float32)
        out[M.sum(axis=1) < self.min_obs] = np.nan
        return out


def test_kumo_forecast_table_uses_benchmark_fallback_and_counts():
    """Sin incluir las ventanas sin parche completo: las que no tienen datos y las que no tienen parche
    completo llevan el benchmark; cualquier previsión no finita también. La tabla final no tiene NaN."""
    kumo, fe, mat, t, fallback = _kumo_toy()
    tab, counts = kumo.forecast_table(_FakeHead(1.0), mat, [t], fe, fallback, log=lambda *_: None)
    tab = tab.set_index("Product")
    assert counts["sin datos (máscara entera a 0)"] == 1 and counts["sin parche completo"] == 1
    assert counts["sin parche completo, excluidas sin comprobar"] == 1
    assert counts["con el benchmark como respaldo"] == 2
    assert tab.loc[1, "fuente"] == "kumo" and tab.loc[1, "f1"] == 1.0
    assert (tab.loc[[2, 3], "fuente"] == "benchmark").all() and (tab.loc[[2, 3], "f1"] == 9.0).all()
    assert not tab[["f1", "f2", "f3"]].isna().any().any()
    tab2, counts2 = kumo.forecast_table(_FakeHead(np.nan), mat, [t], fe, fallback, log=lambda *_: None)
    assert counts2["con parche completo, no finitas"] == 1 and counts2["con el benchmark como respaldo"] == 3
    assert not tab2[["f1", "f2", "f3"]].isna().any().any()
    X, M, _, keys = kumo.windows(mat, [t], seq_len=32, with_target=False)
    assert dict(zip([k[1] for k in keys], kumo.risky(M), strict=True)) == {1: False, 2: True}


def test_kumo_include_no_full_patch_window_by_window_when_predicting():
    """Regla a priori, al predecir: con include_no_full_patch, las ventanas sin parche completo pasan por el
    modelo; las finitas se quedan con la previsión de Kumo y las no finitas van al benchmark. Las ventanas
    sin datos van siempre al benchmark."""
    kumo, fe, mat, t, fallback = _kumo_toy()
    tab, counts = kumo.forecast_table(_FakeHead(1.0, include=True), mat, [t], fe, fallback, log=lambda *_: None)
    tab = tab.set_index("Product")
    assert tab.loc[2, "fuente"] == "kumo" and tab.loc[2, "f1"] == 1.0          # sin parche completo, finita
    assert tab.loc[3, "fuente"] == "benchmark"                                 # sin datos
    assert counts["sin parche completo, no finitas"] == 0 and counts["con el benchmark como respaldo"] == 1
    # Ahora la de B (3 puntos) da NaN: va al benchmark, y A (18 puntos) sigue con Kumo
    tab, counts = kumo.forecast_table(_FakeHead(1.0, min_obs=5, include=True), mat, [t], fe, fallback,
                                      log=lambda *_: None)
    tab = tab.set_index("Product")
    assert tab.loc[2, "fuente"] == "benchmark" and tab.loc[2, "f1"] == 9.0 and tab.loc[1, "fuente"] == "kumo"
    assert counts["sin parche completo, no finitas"] == 1 and counts["con el benchmark como respaldo"] == 2
    assert not tab[["f1", "f2", "f3"]].isna().any().any()


def test_kumo_select_training_window_by_window():
    """Regla a priori, al entrenar: sin la opción, fuera todas las ventanas sin parche completo; con ella,
    dentro las que dan previsión finita y fuera las que no, ventana a ventana."""
    kumo, fe, mat, t, _ = _kumo_toy()
    X, M, Y, keys = kumo.windows(mat, [t - pd.Timedelta(weeks=1), t - pd.Timedelta(weeks=2)], seq_len=32)
    bad = kumo.risky(M)
    assert bad.sum() == 2                                  # B con 1 y 2 semanas de historia
    _, M0, _, c0 = kumo.select_training(_FakeHead(), X, M, Y, include_no_full_patch=False)
    assert len(M0) == len(M) - 2 and c0["sin parche completo, excluidas sin comprobar"] == 2
    _, M1, _, c1 = kumo.select_training(_FakeHead(), X, M, Y, include_no_full_patch=True)
    assert len(M1) == len(M) and c1["sin parche completo, finitas (incluidas)"] == 2
    _, M2, Y2, c2 = kumo.select_training(_FakeHead(min_obs=2), X, M, Y, include_no_full_patch=True)
    assert c2["sin parche completo, finitas (incluidas)"] == 1
    assert c2["sin parche completo, no finitas (excluidas)"] == 1
    assert len(M2) == len(M) - 1 and len(Y2) == len(M2) and c2["usadas"] == len(M2)


def test_kumo_census_counts_window_types():
    """Paso `parches`: recuento por tipo de ventana con el modelo falso. Al predecir: A con parche completo,
    B sin parche completo (finita o no según el modelo) y C sin datos."""
    kumo, fe, mat, t, _ = _kumo_toy()
    c = kumo.census(_FakeHead(), mat, [t], fe, with_target=False)
    assert c == {"ventanas generadas": 2, "sin datos (máscara entera a 0)": 1, "con algún parche completo": 1,
                 "sin parche completo": 1, "sin parche completo, finitas": 1, "sin parche completo, no finitas": 0}
    c = kumo.census(_FakeHead(min_obs=5), mat, [t], fe, with_target=False)
    assert c["sin parche completo, finitas"] == 0 and c["sin parche completo, no finitas"] == 1


def test_kumo_runs_records_kumo_commit(tmp_path):
    """kumo_runs.py guarda el commit de Kumo-TS (git -C $KUMO_DIR rev-parse HEAD) y para con error si
    KUMO_DIR no está definido o no es un repositorio git. Sin torch ni modelo."""
    import subprocess

    from experiments import kumo_runs
    repo = tmp_path / "Kumo-TS"
    sub = repo / "Kumo-Forecast"                      # KUMO_DIR apunta a un subdirectorio del repositorio
    sub.mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    (sub / "model.py").write_text("x = 1\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "c"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = kumo_runs.kumo_commit(str(sub))
    assert rec["kumo_commit"] == head and len(head) == 40 and rec["kumo_cambios_sin_confirmar"] is False
    (sub / "model.py").write_text("x = 2\n")
    assert kumo_runs.kumo_commit(str(sub))["kumo_cambios_sin_confirmar"] is True
    plain = tmp_path / "sin_git"
    plain.mkdir()
    for bad in (str(plain), str(tmp_path / "no_existe"), None, ""):
        with pytest.raises(SystemExit):
            kumo_runs.kumo_commit(bad)
