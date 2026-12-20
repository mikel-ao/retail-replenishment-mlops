"""Fase 1: cálculos pesados, dentro de la imagen de Airflow (Linux). statsforecast no está en la imagen:
se instala aparte en experiments/cache/pylibs (sin tocar la imagen; solo los paquetes que le faltan):

    docker compose run --rm --no-deps -e MPLCONFIGDIR=/tmp/mpl \\
        -e PYTHONPATH=/opt/airflow/project/experiments/cache/pylibs \\
        -v "$PWD/experiments:/opt/airflow/project/experiments" -v "$PWD/docs:/opt/airflow/project/docs:ro" \\
        --entrypoint python airflow /opt/airflow/project/experiments/phase1_runs.py <paso>

Pasos:
  clasicos          previsiones de Croston SBA, TSB, ETS y estacional ingenua en cada semana de pedido,
                    de CAL_START (residuos para la validación) al último lote, con contexto hasta t-1
  ventas            Croston SBA con las ventas tal cual (roturas = venta), solo hasta la validación
  hibrido-val       híbrido de retardo 1: S de cada percentil de la rejilla en las 3 ventanas de
                    validación, 10 semillas (cada ventana reentrena con lo anterior a su inicio)
  (con --retardo 3, los dos pasos del híbrido se hacen con el retardo publicado; con --pico, con la
   variable de semanas desde el pico de la fase 3, experiments/zoo/peak.py)
  hibrido-lotes P   híbrido de retardo 1 en los 17 lotes con el percentil P (0.83 = 1/1,2), 10 semillas, con las
                    mismas versiones y promociones que su ejecución a 0,83 (el modelo cuantílico no
                    interviene en la monitorización, así que las decisiones son las mismas)

Resultados en experiments/cache/phase1/.
"""
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").disabled = True

import pandas as pd  # noqa: E402

from experiments.zoo import classical as K  # noqa: E402
from experiments.zoo import harness, lagged, peak  # noqa: E402
from experiments.zoo import hybrid_replay as hr  # noqa: E402
from experiments.zoo.protocol import CONTEXT_LAG, validation_weeks  # noqa: E402
from experiments.zoo.validation import GRID  # noqa: E402
from retail import backtest, models  # noqa: E402
from retail import config as C  # noqa: E402
from retail.features import feature_columns  # noqa: E402
from retail.pipeline import batches  # noqa: E402

OUT = hr.CACHE / "phase1"
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
LAG = CONTEXT_LAG            # retardo del híbrido; `--retardo 3` para el publicado (los clásicos, siempre t-1)
VARIANT = ""                 # "pico" con --pico (fase 3)
VAL_START = validation_weeks()[0]
CAL_START = VAL_START - pd.Timedelta(weeks=CONTEXT_LAG + C.HORIZON - 1 + K.CAL_WEEKS - 1)
MODELS = ["croston_sba", "tsb", "seasonal_naive", "ets"]


def origins(end):
    return list(pd.date_range(CAL_START, end, freq="7D"))


def clasicos(df, fe, names=MODELS, value="demand_imp", end=C.STREAM_END, suffix=""):
    fe = fe.assign(demand_imp=K.impute(fe))
    for name in names:
        path = OUT / f"{name}{suffix}_{hr.local_env()}.parquet"
        if path.exists():
            print(path.name, "ya existe")
            continue
        t0 = time.time()
        fc = K.forecast_origins(fe, name, origins(end), value=value, log=lambda *_: None)
        OUT.mkdir(parents=True, exist_ok=True)
        fc.to_parquet(path)
        print(f"{name}{suffix}: {fc['week'].nunique()} semanas de pedido en {time.time() - t0:.0f} s", flush=True)


def q_levels(df, fe, cutoff, seed, alpha, mask) -> pd.Series:
    """S del cuantílico entrenado con lo anterior a `cutoff`, en el percentil `alpha`."""
    comp = hr.prophet_components(df, cutoff)
    fx = lagged.add_prophet_features(fe, comp, LAG)
    feats = feature_columns(fx)              # las mismas que models.fit_xgb usa por defecto
    train_q = fx[fx["week"] <= cutoff - pd.Timedelta(weeks=C.HORIZON)]
    q = models.fit_xgb(train_q, {**models.quantile_params(), "quantile_alpha": alpha, "random_state": seed},
                       feats, target="y3")
    return models.predict_xgb(q, fx[mask])


def hibrido_val(df, fe):
    path = OUT / f"hibrido_val_lag{LAG}{VARIANT}_{hr.local_env()}.parquet"
    if path.exists():
        print(path.name, "ya existe")
        return
    out = []
    for seed in SEEDS:
        t0 = time.time()
        for start, end in backtest.windows():
            mask = fe["week"].between(start, end)
            for p in GRID:
                out.append(pd.DataFrame({"S": q_levels(df, fe, start, seed, p, mask), "p": p, "seed": seed}))
        print(f"hibrido-val semilla {seed}: {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(out).rename_axis("row").reset_index().to_parquet(path)


def hibrido_lotes(df, fe, p: float):
    if round(p, 2) == 0.83:
        p = C.CRITICAL_RATIO
    path = OUT / f"hibrido_lotes_lag{LAG}{VARIANT}_p{p:.2f}_{hr.local_env()}.parquet"
    if path.exists():
        print(path.name, "ya existe")
        return
    prod = hr.CACHE / "production"
    stream = fe["week"].between(C.STREAM_START, C.STREAM_END)
    out = []
    for seed in SEEDS:
        t0 = time.time()
        ev = pd.read_csv(prod / f"lag{LAG}{VARIANT}_s{seed}_{hr.local_env()}_eventos.csv")
        promoted = ev[ev["event"] == "promoted"]
        cutoffs = {1: C.STREAM_START} | {int(r.version): next(b for b in batches() if b.number == r.batch).end
                                        + pd.Timedelta(weeks=1) for r in promoted.itertuples()}
        promoted_in = {1: 0} | {int(r.version): int(r.batch) for r in promoted.itertuples()}
        S, S_frozen = pd.Series(index=fe.index[stream], dtype=float), None
        for v, cutoff in cutoffs.items():
            lv = q_levels(df, fe, cutoff, seed, p, stream)
            if v == 1:
                S_frozen = lv
            for b in batches():
                champ = max(vv for vv, pb in promoted_in.items() if pb < b.number)
                if champ == v:
                    rows = fe.index[fe["week"].between(b.start, b.end)]
                    S.loc[rows] = lv.loc[rows]
        out.append(pd.DataFrame({"S": S, "S_frozen": S_frozen, "seed": seed}))
        print(f"hibrido-lotes p={p:.2f} semilla {seed}: {len(cutoffs)} versiones, {time.time() - t0:.0f} s", flush=True)
    pd.concat(out).rename_axis("row").reset_index().to_parquet(path)


def main(args):
    global LAG, VARIANT
    if "--pico" in args:
        VARIANT = "pico"
        args = [a for a in args if a != "--pico"]
    if "--retardo" in args:
        i = args.index("--retardo")
        LAG = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    df, _ = harness.dataset()
    fe = lagged.build_features(df, LAG)
    if VARIANT == "pico":
        fe = peak.add_feature(fe, df)
    step = args[0]
    if step == "clasicos":
        clasicos(df, fe, args[1:] or MODELS)
    elif step == "ventas":
        clasicos(df, fe, ["croston_sba"], value="sales", end=validation_weeks()[-1], suffix="_ventas")
    elif step == "hibrido-val":
        hibrido_val(df, fe)
    elif step == "hibrido-lotes":
        hibrido_lotes(df, fe, float(args[1]))


if __name__ == "__main__":
    main(sys.argv[1:])
