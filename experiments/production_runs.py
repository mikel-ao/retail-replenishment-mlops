"""Producción simulada del híbrido (experiments/zoo/production.py) con varios retardos y semillas.
Todo se entrena dentro de la imagen de Airflow (Linux, xgboost 3.2.0):

    docker compose run --rm --no-deps -e MPLCONFIGDIR=/tmp/mpl \\
        -v "$PWD/experiments:/opt/airflow/project/experiments" -v "$PWD/docs:/opt/airflow/project/docs:ro" \\
        -v "$MODEL_CACHE:/tmp/vn2-model-cache:ro" \\
        --entrypoint python airflow /opt/airflow/project/experiments/production_runs.py validar

    ... production_runs.py semillas 3 1          (retardos 3 y 1, 10 semillas)
    ... production_runs.py semillas 3 --pico     (fase 3: con la variable de semanas desde el pico)

`validar`: retardo 3 y semilla 42 partiendo del v1 registrado (entrenado en el Mac). Todo lo demás se
entrena aquí, como en producción, así que tiene que dar las mismas decisiones, duelos y costes que
docs/export/v1_p0833 (MODEL_CACHE: la caché local de modelos de registry.load_version).

Resultados en experiments/cache/production/: costes y métricas por lote, monitorización y eventos.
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

from experiments.zoo import harness, lagged, peak, production  # noqa: E402
from experiments.zoo import hybrid_replay as hr  # noqa: E402
from experiments.zoo import protocol as P  # noqa: E402

OUT = hr.CACHE / "production"
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def evaluate(r: dict, df, fe, name: str) -> pd.DataFrame:
    out = []
    for model, key in ((name, ""), (name.replace("sistema", "congelado"), "_frozen")):
        fc = harness.Forecast(model, r[f"S{key}"], r[f"mean{key}"])
        out.append(harness.evaluate(fc, df, fe))
    return pd.concat(out, ignore_index=True)


def one(df, lag: int, seed: int, v1=None, tag: str | None = None, pico: bool = False):
    tag = tag or f"lag{lag}{'pico' if pico else ''}_s{seed}_{hr.local_env()}"
    if (OUT / f"{tag}_costes.csv").exists():
        print(tag, "ya existe")
        return
    fe = lagged.build_features(df, lag)
    if pico:
        fe = peak.add_feature(fe, df)
    t0 = time.time()
    if v1 == "registrado":
        bm = pd.read_csv(P.PUBLISHED_DIR / "batch_metrics.csv")
        v1 = production.load_registered(1, float(bm.loc[bm["batch"] == 1, "wape_ref"].iloc[0]), lag, fe)
    r = production.run(df, fe, lag, seed, v1=v1)
    OUT.mkdir(parents=True, exist_ok=True)
    res = evaluate(r, df, fe, f"sistema (retardo {lag}{', pico' if pico else ''})").assign(lag=lag, seed=seed)
    res.to_csv(OUT / f"{tag}_costes.csv", index=False)
    r["metrics"].assign(lag=lag, seed=seed).to_csv(OUT / f"{tag}_monitorizacion.csv", index=False)
    r["events"].assign(lag=lag, seed=seed).to_csv(OUT / f"{tag}_eventos.csv", index=False)
    pd.DataFrame({"S": r["S"], "mean": r["mean"], "S_frozen": r["S_frozen"],
                  "mean_frozen": r["mean_frozen"]}).to_parquet(OUT / f"{tag}_niveles.parquet")
    tot = res.groupby("model")["cost"].sum()
    print(f"{tag}: " + ", ".join(f"{k} {v:,.1f} €" for k, v in tot.items())
          + f" · {int((r['events'].get('event') == 'promoted').sum()) if len(r['events']) else 0} promociones"
          + f" · wape_ref v1 {r['wape_ref_v1']:.4f} ({time.time() - t0:.0f} s)", flush=True)


def main(args):
    df, _ = harness.dataset()
    if args[0] == "validar":
        one(df, 3, 42, v1="registrado", tag="validacion_lag3_s42_v1registrado")
    elif args[0] == "semillas":
        pico = "--pico" in args
        for seed in SEEDS:
            for lag in (int(a) for a in args[1:] if not a.startswith("--")):
                one(df, lag, seed, pico=pico)


if __name__ == "__main__":
    main(sys.argv[1:])
