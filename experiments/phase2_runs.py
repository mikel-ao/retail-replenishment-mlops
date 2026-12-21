"""Fase 2: inferencia de los modelos preentrenados en el Mac (CPU), un modelo por proceso para liberar la
memoria al terminar.

    python experiments/phase2_runs.py chronos2 --comprobar   dos ejecuciones de 2 semanas: ¿idénticas?
    python experiments/phase2_runs.py chronos2               semanas de validación (12) y lotes (67)

Modelos: chronos2, tirex, timesfm25. Resultados en experiments/cache/phase2/<modelo>.parquet.
"""
import gc
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from experiments.zoo import harness, lagged  # noqa: E402
from experiments.zoo import hybrid_replay as hr  # noqa: E402
from experiments.zoo import pretrained as PT  # noqa: E402
from experiments.zoo.protocol import stream_weeks, validation_weeks  # noqa: E402

OUT = hr.CACHE / "phase2"


def main(args):
    name = args[0]
    torch.manual_seed(0)
    torch.set_num_threads(8)
    df, _ = harness.dataset()
    fe = lagged.build_features(df, 1)
    runner = PT.RUNNERS[name]()
    t0 = time.time()
    runner.load()
    print(f"{name}: cargado en {time.time() - t0:.0f} s", flush=True)
    if "--comprobar" in args:
        weeks = [validation_weeks()[0], stream_weeks()[-1]]
        a = PT.forecast_origins(runner, fe, weeks)
        b = PT.forecast_origins(runner, fe, weeks)
        qc = [c for c in a.columns if c.startswith("q")]
        diff = float(np.abs(a[qc].to_numpy() - b[qc].to_numpy()).max())
        print(f"{name}: máx. |Δ| entre dos ejecuciones = {diff:.3g}", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    fc = PT.forecast_origins(runner, fe, validation_weeks() + stream_weeks(), log=lambda *_: None)
    fc.to_parquet(OUT / f"{name}.parquet")
    per = fc.groupby("week")["seconds"].first()
    print(f"{name}: {len(per)} semanas de pedido, {per.mean():.1f} s por semana (599 series), "
          f"{per.sum():.0f} s en total", flush=True)
    del runner
    gc.collect()


if __name__ == "__main__":
    main(sys.argv[1:])
