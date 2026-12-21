"""Producción simulada del híbrido fuera del stack: las mismas reglas que src/retail/pipeline.py, sin
MLflow ni Postgres, con el retardo de información y la semilla como parámetros.

Por lote (como run_batch):
  1. El champion prevé las semanas del lote: media (para el WAPE) y nivel objetivo S (para pedir).
  2. Monitorización: calidad, WAPE / WAPE de referencia, drift de Evidently frente a las 52 semanas
     anteriores al corte del champion, y monitor.decide.
  3. Si toca reentrenar: duelo (challenger entrenado sin las 2 últimas semanas del lote contra el
     champion en esas semanas) y, si gana por más de un 1 %, promoción reentrenando con el lote completo.
Las decisiones salen de las reglas, no se copian de lo publicado.

El WAPE de referencia del modelo inicial es el WAPE medio del híbrido en las 3 ventanas de validación
de 2022 (como scripts/train_initial.py); el de un modelo promocionado, el WAPE del challenger en su duelo.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from retail import backtest, models, monitor
from retail import config as C
from retail.metrics import wape
from retail.pipeline import batches

from . import hybrid_replay as hr
from . import lagged


@dataclass
class Champion:
    version: int
    cutoff: pd.Timestamp          # última semana de entrenamiento (la etiqueta `cutoff` del registro)
    model: object
    q_model: object | None
    comp: pd.DataFrame
    wape_ref: float
    fx: pd.DataFrame = field(repr=False, default=None)


def _xgb_params(seed):
    return {} if seed is None else {"random_state": seed}


def train(df, fe, train_before: pd.Timestamp, lag: int, seed, quantile: bool = True):
    """Prophet + XGBoost (media y, si `quantile`, cuantílico) con lo anterior a `train_before`."""
    comp = hr.prophet_components(df, train_before)
    fx = lagged.add_prophet_features(fe, comp, lag)
    model = models.fit_xgb(fx[fx["week"] < train_before], _xgb_params(seed))
    q_model = None
    if quantile:
        train_q = fx[fx["week"] <= train_before - pd.Timedelta(weeks=C.HORIZON)]
        q_model = models.fit_xgb(train_q, {**models.quantile_params(C.CRITICAL_RATIO), **_xgb_params(seed)},
                                 model.features_, target="y3")
    return model, q_model, comp, fx


def initial_wape_ref(df, fe, lag: int, seed) -> float:
    """WAPE medio del híbrido en las 3 ventanas de validación de 2022 (train_initial.py)."""
    def f(d, start):
        model, _, _, fx = train(df, fe, start, lag, seed, quantile=False)
        return models.predict_xgb(model, fx)
    return float(backtest.run(fe, {"hybrid": f})["wape"].mean())


def load_registered(version: int, wape_ref: float, lag: int, fe) -> Champion:
    """Una versión registrada, leída de la caché local de modelos (registry.CACHE_DIR), sin servidor."""
    import xgboost as xgb

    from retail.registry import CACHE_DIR, MODEL_NAME
    art = Path(CACHE_DIR) / MODEL_NAME / str(version) / "artifacts"
    meta = json.loads((art / "meta.json").read_text())
    m, q = xgb.XGBRegressor(), xgb.XGBRegressor()
    m.load_model(art / "xgb.json")
    q.load_model(art / "xgb_q.json")
    m.features_ = q.features_ = meta["features"]
    comp = pd.read_csv(art / "prophet_components.csv", parse_dates=["week"])
    return Champion(version, pd.Timestamp(meta["cutoff"]), m, q, comp, wape_ref,
                    lagged.add_prophet_features(fe, comp, lag))


def run(df, fe, lag: int, seed, v1: Champion | None = None, log=print) -> dict:
    """Los 17 lotes. Devuelve S y media por fila del sistema y del congelado (v1), el registro de
    monitorización por lote y los eventos de duelo y promoción."""
    n_series = df.groupby(C.ID_COLS).ngroups
    if v1 is None:
        model, q, comp, fx = train(df, fe, C.STREAM_START, lag, seed)
        v1 = Champion(1, C.TRAIN_END, model, q, comp, initial_wape_ref(df, fe, lag, seed), fx)
    champ, frozen, version = v1, v1, 1
    stream = fe["week"].between(C.STREAM_START, C.STREAM_END)
    S, mean = pd.Series(np.nan, index=fe.index[stream]), pd.Series(np.nan, index=fe.index[stream])
    S_frozen = models.predict_xgb(frozen.q_model, frozen.fx[stream])
    mean_frozen = models.predict_xgb(frozen.model, frozen.fx[stream])
    metrics, events = [], []

    for b in batches():
        rows = champ.fx[champ.fx["week"].between(b.start, b.end)].copy()
        rows["prediction"] = models.predict_xgb(champ.model, rows)
        S.loc[rows.index] = models.predict_xgb(champ.q_model, rows)
        mean.loc[rows.index] = rows["prediction"]

        q = monitor.quality_report(rows, n_series, b.weeks)
        m = {"batch": b.number, "model_version": champ.version, **q, "wape": None, "wape_ref": champ.wape_ref,
             "wape_ratio": None, "drift_share": None}
        if q["quality_ok"]:
            m["wape"] = wape(rows["demand_obs"], rows["prediction"])
            m["wape_ratio"] = m["wape"] / champ.wape_ref
            ref = champ.fx[champ.fx["week"].between(champ.cutoff - pd.Timedelta(weeks=C.REF_WEEKS - 1),
                                                    champ.cutoff)].copy()
            ref["prediction"] = models.predict_xgb(champ.model, ref)
            drift, _ = monitor.drift_report(ref, rows)
            feats = {k: v for k, v in drift.items() if k != "prediction"}
            m["drift_share"] = sum(v > C.DRIFT_THRESHOLD for v in feats.values()) / len(feats)
        m["decision"] = monitor.decide(q["quality_ok"], m["wape_ratio"], m["drift_share"])

        if m["decision"].startswith("retrain"):
            duel_start = b.end - pd.Timedelta(weeks=C.DUEL_WEEKS - 1)
            ch_model, _, _, ch_fx = train(df, fe, duel_start, lag, seed, quantile=False)
            hold = ch_fx["week"].between(duel_start, b.end)
            w_ch = wape(ch_fx.loc[hold, "demand_obs"], models.predict_xgb(ch_model, ch_fx[hold]))
            w_champ = wape(champ.fx.loc[hold, "demand_obs"], models.predict_xgb(champ.model, champ.fx[hold]))
            win = w_ch <= w_champ * (1 - C.PROMOTION_MIN_GAIN)
            ev = {"batch": b.number, "event": "promoted" if win else "rejected", "champion_version": champ.version,
                  "wape_candidate": w_ch, "wape_champion": w_champ, "trigger": m["decision"]}
            if win:
                version += 1
                model, qm, comp, fx = train(df, fe, b.end + pd.Timedelta(weeks=1), lag, seed)
                champ = Champion(version, b.end, model, qm, comp, w_ch, fx)
                ev["version"] = version
            events.append(ev)
        metrics.append(m)
        log(f"  lote {b.number:2d}: v{m['model_version']} wape {m['wape']:.3f} / {m['wape_ref']:.3f} "
            f"drift {m['drift_share']:.2f} → {m['decision']}"
            + (f" · duelo {events[-1]['wape_candidate']:.3f} vs {events[-1]['wape_champion']:.3f} "
               f"{events[-1]['event']}" if events and events[-1]["batch"] == b.number else ""))

    return {"S": S, "mean": mean, "S_frozen": S_frozen, "mean_frozen": mean_frozen,
            "metrics": pd.DataFrame(metrics), "events": pd.DataFrame(events), "wape_ref_v1": v1.wape_ref}
