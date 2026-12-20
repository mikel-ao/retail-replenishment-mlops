"""Fase 4: Kumo Forecast (NVIDIA) en el PC Linux con GPU. Pasos de instalación: experiments/kumo_instalacion.md.

    export KUMO_DIR=~/src/Kumo-TS/Kumo-Forecast        # repositorio de NVIDIA (contiene model.py)
    python experiments/kumo_runs.py prueba              # 2 semanas de pedido y 1 época: instalación y tiempos
    python experiments/kumo_mascara.py                  # ¿la máscara cambia algo frente al relleno a ceros?
    python experiments/kumo_runs.py comprobar           # dos entrenamientos iguales → ¿mismas previsiones?
    python experiments/kumo_runs.py congelado           # cabeza entrenada una vez (antes del primer lote)
    python experiments/kumo_runs.py sistema             # cabeza reentrenada al empezar cada lote

Resultados en experiments/cache/phase4/: kumo_<variante>.parquet (formato de los clásicos),
kumo_<variante>_entrenamientos.csv, kumo_<variante>_mascara.csv (porcentaje de puntos enmascarados) y
kumo_<variante>_respaldo.csv (filas con la previsión del benchmark como respaldo, y por qué).
La máscara es la misma al entrenar la cabeza y al predecir: las dos usan kumo.windows.
El análisis (percentil de validación y costes) se hace luego en el Mac con el cuaderno 05, igual que para
los clásicos.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
if os.environ.get("KUMO_DIR"):
    sys.path.insert(0, os.environ["KUMO_DIR"])
# Determinismo en GPU: cuBLAS necesita esto para que torch.use_deterministic_algorithms no falle
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.kumo_mascara import mask_stats  # noqa: E402
from experiments.zoo import harness, kumo, lagged  # noqa: E402
from experiments.zoo import hybrid_replay as hr  # noqa: E402
from experiments.zoo.classical import CAL_WEEKS  # noqa: E402
from experiments.zoo.protocol import validation_weeks  # noqa: E402
from retail import config as C  # noqa: E402

OUT = hr.CACHE / "phase4"
VAL_START = validation_weeks()[0]
CAL_START = VAL_START - pd.Timedelta(weeks=1 + C.HORIZON - 1 + CAL_WEEKS - 1)   # como en phase1_runs.py


def environment() -> str:
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sin GPU"
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    return f"torch {torch.__version__} · CUDA {torch.version.cuda} · {gpu} · capacidad {cap}"


def main(args):
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    step = args[0]
    print(environment(), flush=True)
    df, _ = harness.dataset()
    fe = lagged.build_features(df, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    if step == "prueba":
        cfg = kumo.KumoConfig(epochs=1, train_stride=8)
        head = kumo.KumoHead(cfg).build()
        mat = kumo.demand_matrix(fe)
        X, M, Y, _ = kumo.windows(mat, kumo.training_origins(mat, VAL_START, 8))
        keep = ~kumo.risky(M)                            # las mismas exclusiones que kumo.run
        X, M, Y = X[keep], M[keep], Y[keep]
        print(head.fit(X, M, Y))
        t0 = time.time()
        from experiments.zoo.benchmark_fair import forecasts as benchmark_forecasts
        f, _ = kumo.forecast_table(head, mat, [VAL_START, C.STREAM_END], fe[["Store", "Product", "week"]],
                                   benchmark_forecasts(fe, [VAL_START, C.STREAM_END]))
        print(f"previsión de 2 semanas de pedido: {time.time() - t0:.1f} s\n", f.describe().round(2))
    elif step == "comprobar":
        cfg = kumo.KumoConfig(epochs=1, train_stride=8)
        mat = kumo.demand_matrix(fe)
        X, M, Y, _ = kumo.windows(mat, kumo.training_origins(mat, VAL_START, 8))
        keep = ~kumo.risky(M)                            # las mismas exclusiones que kumo.run
        X, M, Y = X[keep], M[keep], Y[keep]
        res = []
        for _ in range(2):
            head = kumo.KumoHead(cfg).build()
            head.fit(X, M, Y, log=lambda *_: None)
            from experiments.zoo.benchmark_fair import forecasts as benchmark_forecasts
            tab, _ = kumo.forecast_table(head, mat, [VAL_START], fe[["Store", "Product", "week"]],
                                         benchmark_forecasts(fe, [VAL_START]), log=lambda *_: None)
            res.append(tab[["f1", "f2", "f3"]].to_numpy())
            del head
            torch.cuda.empty_cache()
        print(f"máx. |Δ| entre dos entrenamientos = {np.abs(res[0] - res[1]).max():.3g}")
    elif step in ("congelado", "sistema"):
        mat = kumo.demand_matrix(fe)
        stats = []
        for label, origins, target in (
                ("entrenamiento (todo lo anterior al último lote)",
                 kumo.training_origins(mat, C.STREAM_END - pd.Timedelta(weeks=3)), True),
                ("predicción (2022 y lotes)", list(pd.date_range(CAL_START, C.STREAM_END, freq="7D")), False)):
            _, M, _, _ = kumo.windows(mat, origins, with_target=target)
            stats.append({"muestras": label, "n": len(M), **mask_stats(M)})
        stats = pd.DataFrame(stats)
        stats.to_csv(OUT / f"kumo_{step}_mascara.csv", index=False)
        print(stats.round(2).to_string(index=False), flush=True)
        t0 = time.time()
        tab, trainings, fallbacks = kumo.run(fe, step, CAL_START)
        tab.to_parquet(OUT / f"kumo_{step}.parquet")
        pd.DataFrame(trainings).to_csv(OUT / f"kumo_{step}_entrenamientos.csv", index=False)
        fb = pd.DataFrame(fallbacks)
        fb.to_csv(OUT / f"kumo_{step}_respaldo.csv", index=False)
        print(fb.to_string(index=False), flush=True)
        print(f"kumo {step}: {tab['week'].nunique()} semanas de pedido en {time.time() - t0:.0f} s "
              f"({sum(t['seconds'] for t in trainings):.0f} s entrenando)")


if __name__ == "__main__":
    main(sys.argv[1:])
