"""Fase 2: modelos preentrenados zero-shot (Chronos-2, TiRex, TimesFM 2.5) en CPU.

Para cada semana de pedido t, cada serie entra con su demanda observada desde la primera venta hasta
t-1 (regla de VN2). Las semanas sin stock van como NaN: Chronos-2 y TiRex los aceptan de forma nativa;
TimesFM 2.5 quita los NaN iniciales e interpola linealmente los intermedios (su propio preprocesado).
Ningún modelo se reentrena: el único «ajuste» es el percentil, elegido en la validación de 2022.

Cuantiles nativos de cada modelo para las semanas t, t+1, t+2 (horizontes 1-3):
  Chronos-2: 21 niveles (0,01 … 0,99). TiRex y TimesFM 2.5: deciles 0,1 … 0,9.
Percentil de la demanda de 3 semanas, dos métodos (protocol.py):
  (a) muestreo independiente por paso a partir de las funciones cuantil (colas cortadas en el nivel extremo);
  (b) suma de cuantiles por paso (cota superior).
Se elige el de cobertura más cercana al 83,3 % con p = 0,833 en la validación.
"""
import time

import numpy as np
import pandas as pd

from retail import config as C

from . import harness
from . import validation as V
from .protocol import CONTEXT_LAG, context_panel, coverage, samples_from_quantiles, stream_weeks, validation_weeks

MODELS = ("chronos2", "tirex", "timesfm25")
N_SAMPLES = 2000


class Runner:
    name = ""
    levels: list[float] = []

    def load(self):
        raise NotImplementedError

    def predict(self, contexts: list[np.ndarray], h: int) -> np.ndarray:
        """Cuantiles (series, h, niveles)."""
        raise NotImplementedError


class Chronos2(Runner):
    name = "chronos2"

    def load(self):
        from chronos import Chronos2Pipeline
        self.pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
        self.levels = list(self.pipe.quantiles)

    def predict(self, contexts, h):
        import torch
        q, _ = self.pipe.predict_quantiles([torch.tensor(c, dtype=torch.float32) for c in contexts],
                                           prediction_length=h, quantile_levels=self.levels, batch_size=256)
        return np.stack([x[0].numpy() for x in q])


class TiRex(Runner):
    name = "tirex"
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def load(self):
        from tirex import load_model
        self.model = load_model("NX-AI/TiRex", device="cpu", backend="torch")

    def predict(self, contexts, h):
        import torch
        q, _ = self.model.forecast(context=[torch.tensor(c, dtype=torch.float32) for c in contexts],
                                   prediction_length=h, output_type="numpy", batch_size=256)
        return np.asarray(q)


class TimesFM25(Runner):
    name = "timesfm25"
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def load(self):
        import timesfm
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        self.model.compile(timesfm.ForecastConfig(
            max_context=512, max_horizon=128, per_core_batch_size=128, normalize_inputs=True,
            use_continuous_quantile_head=True, force_flip_invariance=True, infer_is_positive=True,
            fix_quantile_crossing=True))

    def predict(self, contexts, h):
        _, q = self.model.forecast(horizon=h, inputs=[np.asarray(c, float) for c in contexts])
        return np.asarray(q)[:, :h, 1:]          # índice 0 = media; 1-9 = deciles


CALENDAR = ["weekofyear", "is_christmas", "is_christmas_prev", "is_thanksgiving", "is_thanksgiving_prev",
            "is_easter", "is_easter_prev", "is_july4", "is_july4_prev"]


class Chronos2Cov(Chronos2):
    """Chronos-2 con covariables: calendario (conocido también para t, t+1, t+2) y jerarquía del producto
    y de la tienda (constante por serie, categórica; Chronos-2 la codifica por objetivo)."""
    name = "chronos2_cov"

    def predict_at(self, fe, t, idx, contexts, h):
        import torch
        cal = fe.drop_duplicates("week").set_index("week")[CALENDAR].astype(float)
        cal = cal.reindex(pd.date_range(fe["week"].min(), pd.Timestamp(t) + pd.Timedelta(weeks=h), freq="7D")).ffill()
        hier = fe.drop_duplicates(C.ID_COLS).set_index(C.ID_COLS)[C.HIERARCHY].astype(str)
        future = cal.loc[pd.date_range(t, periods=h, freq="7D")]
        inputs = []
        for key, c in zip(idx, contexts, strict=True):
            past = cal.loc[pd.date_range(end=pd.Timestamp(t) - pd.Timedelta(weeks=CONTEXT_LAG), periods=len(c),
                                         freq="7D")]
            pc = {k: past[k].to_numpy() for k in CALENDAR}
            fc = {k: future[k].to_numpy() for k in CALENDAR}
            for k in C.HIERARCHY:
                v = hier.loc[(int(key[0]), int(key[1])), k] if (int(key[0]), int(key[1])) in hier.index else "?"
                pc[k], fc[k] = np.array([v] * len(c)), np.array([v] * h)
            inputs.append({"target": torch.tensor(c, dtype=torch.float32), "past_covariates": pc,
                           "future_covariates": fc})
        q, _ = self.pipe.predict_quantiles(inputs, prediction_length=h, quantile_levels=self.levels, batch_size=256)
        return np.stack([x[0].numpy() for x in q])


RUNNERS = {"chronos2": Chronos2, "tirex": TiRex, "timesfm25": TimesFM25, "chronos2_cov": Chronos2Cov}


def contexts_at(fe: pd.DataFrame, t) -> tuple[pd.MultiIndex, list[np.ndarray]]:
    """Demanda observada de cada serie desde su primera semana hasta t-1 (NaN en roturas)."""
    m = context_panel(fe, t, lag=CONTEXT_LAG)
    out = []
    for row in m.to_numpy(float):
        first = np.argmax(~np.isnan(row)) if (~np.isnan(row)).any() else len(row) - 1
        c = row[first:]
        out.append(c if (~np.isnan(c)).any() else np.zeros(1))
    return m.index, out


def forecast_origins(runner: Runner, fe, origins, log=print) -> pd.DataFrame:
    """Cuantiles de las semanas t, t+1, t+2 en cada semana de pedido. Una fila por serie, semana y horizonte."""
    rows = []
    for t in origins:
        idx, ctx = contexts_at(fe, t)
        t0 = time.perf_counter()
        raw = (runner.predict_at(fe, t, idx, ctx, C.HORIZON) if hasattr(runner, "predict_at")
               else runner.predict(ctx, C.HORIZON))
        q = np.maximum.accumulate(np.clip(raw, 0, None), axis=-1)
        secs = time.perf_counter() - t0
        for h in range(C.HORIZON):
            d = pd.DataFrame(q[:, h, :], columns=[f"q{lv:g}" for lv in runner.levels])
            d["Store"], d["Product"] = idx.get_level_values(0).astype(int), idx.get_level_values(1).astype(int)
            d["week"], d["h"], d["seconds"] = pd.Timestamp(t), h + 1, secs
            rows.append(d)
        log(f"  {runner.name} {pd.Timestamp(t).date()}: {len(ctx)} series, {secs:.1f} s")
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- del cuantil por paso a S
def to_array(fc: pd.DataFrame, fe: pd.DataFrame):
    """Cuantiles (filas de fe, 3, niveles) alineados con fe, y los niveles."""
    qcols = [c for c in fc.columns if c.startswith("q")]
    levels = [float(c[1:]) for c in qcols]
    wide = fc.pivot_table(index=["Store", "Product", "week"], columns="h", values=qcols)
    key = fe[C.ID_COLS + ["week"]].astype({c: int for c in C.ID_COLS})
    key = pd.MultiIndex.from_frame(key)
    wide = wide.reindex(key)
    ok = wide.notna().all(axis=1).to_numpy()
    arr = np.stack([wide[[(c, h) for c in qcols]].to_numpy() for h in (1, 2, 3)], axis=1)
    return fe.index[ok], arr[ok], levels


def target_levels(arr: np.ndarray, levels, ps, method: str, seed: int = 0) -> dict[float, np.ndarray]:
    """S para cada percentil de `ps` con el método (a) muestreo o (b) suma de cuantiles."""
    if method == "b":
        return {p: np.array([sum(np.interp(p, levels, arr[i, h]) for h in range(3)) for i in range(len(arr))])
                for p in ps}
    out = {p: np.empty(len(arr)) for p in ps}
    for start in range(0, len(arr), 5000):
        sl = slice(start, start + 5000)
        sums = samples_from_quantiles(arr[sl], levels, n=N_SAMPLES, seed=seed + start).sum(axis=-1)
        for p in ps:
            out[p][sl] = np.quantile(sums, p, axis=-1)
    return out


def decisions(fc: pd.DataFrame, df, fe, extend: bool = True) -> dict:
    """Método por calibración y percentil por coste de validación (con ampliación si cae en el borde)."""
    vweeks = validation_weeks()
    idx, arr, levels = to_array(fc, fe)
    rows_val = fe.loc[idx, "week"].isin(vweeks).to_numpy()
    ps = list(V.GRID) + list(V.EXTENSION)
    S = {m: target_levels(arr[rows_val], levels, ps, m) for m in "ab"}
    y3 = fe.loc[idx[rows_val], "y3"]
    calib = {m: coverage(y3, S[m][C.CRITICAL_RATIO]) for m in "ab"}
    method = min(calib, key=lambda m: abs(calib[m] - C.CRITICAL_RATIO))
    costs = {}

    def run(p):
        s = pd.Series(S[method][p], index=idx[rows_val])
        costs[p] = {**V.cost_summary(s, df, fe, vweeks), **V.dwell(V.play(s, df, fe, vweeks))}

    for p in V.GRID:
        run(p)
    for p in V.EXTENSION:
        if not extend or min(costs, key=lambda q: costs[q]["cost"]) != min(costs):
            break
        run(p)
    val = pd.DataFrame(costs).T.sort_index()
    return {"calibration": calib, "method": method, "validation": val, "p_star": V.choose_percentile(val["cost"]),
            "levels": levels}


def stream(name: str, fc: pd.DataFrame, dec: dict, df, fe) -> pd.DataFrame:
    """Coste por lote con 0,833 y con el percentil de validación; media = mediana del horizonte 1."""
    idx, arr, levels = to_array(fc, fe)
    rows = fe.loc[idx, "week"].isin(stream_weeks()).to_numpy()
    idx, arr = idx[rows], arr[rows]
    secs = float(fc[fc["week"].isin(stream_weeks())].groupby("week")["seconds"].first().sum())
    median = pd.Series([np.interp(0.5, levels, a[0]) for a in arr], index=idx)
    S = target_levels(arr, levels, [C.CRITICAL_RATIO, dec["p_star"]], dec["method"])
    out = []
    for label, p in (("0,83", C.CRITICAL_RATIO), ("validación", dec["p_star"])):
        f = harness.Forecast(f"{name} (p {label})", pd.Series(S[p], index=idx), median, secs)
        out.append(harness.evaluate(f, df, fe).assign(p=p, percentile=label))
    return pd.concat(out, ignore_index=True)
