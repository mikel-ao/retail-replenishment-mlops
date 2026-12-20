"""Variabilidad del híbrido por la semilla de XGBoost: sistema (v1-v10, promociones publicadas) y congelado
(v1) con varias semillas. Se ejecuta dentro de la imagen de Airflow, que es la que entrenó v2-v10
(xgboost 3.2.0), para que la semilla 42 sea la cifra publicada:

    docker compose run --rm --no-deps \\
        -v "$PWD/experiments:/opt/airflow/project/experiments" -v "$PWD/docs:/opt/airflow/project/docs:ro" \\
        --entrypoint python airflow /opt/airflow/project/experiments/seeds.py

Después, en el Mac, `python experiments/seeds.py --produccion` entrena v1 con cada semilla en el Mac
(donde lo entrenó train_initial.py) y lo combina con v2-v10 de la imagen de Airflow: es el reparto de
entornos de producción, y con la semilla 42 da las cifras publicadas.

Escribe experiments/cache/seeds_<entorno>.csv: coste y métricas por semilla, modelo y lote.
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

from experiments.zoo import harness  # noqa: E402
from experiments.zoo import hybrid_replay as hr  # noqa: E402
from experiments.zoo.protocol import stream_weeks  # noqa: E402

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]   # 42 es la de XGB_PARAMS (la publicada)


LINUX = "linux-xgb3.2.0"   # la imagen de Airflow


def main(produccion: bool = False):
    envs = {v: LINUX for v in range(2, 11)} if produccion else None
    df, fe = harness.dataset()
    weeks = stream_weeks()
    out = []
    for seed in SEEDS:
        t0 = time.time()
        for retrain in (True, False):
            m = hr.Hybrid(df, retrain=retrain, seed=seed, envs=envs)
            r = harness.evaluate(harness.forecast_target_levels(m, fe, weeks), df, fe)
            out.append(r.assign(seed=seed))
        last = pd.concat(out[-2:]).groupby("model")["cost"].sum()
        print(f"semilla {seed}: " + ", ".join(f"{k} {v:,.1f} €" for k, v in last.items())
              + f" ({time.time() - t0:.0f} s)", flush=True)
    res = pd.concat(out, ignore_index=True)
    path = hr.CACHE / f"seeds_{'produccion' if produccion else hr.local_env()}.csv"
    res.to_csv(path, index=False)
    print("guardado", path)


if __name__ == "__main__":
    main(produccion="--produccion" in sys.argv)
