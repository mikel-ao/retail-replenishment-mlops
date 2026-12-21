"""Fase 4: Kumo Forecast (NVIDIA) en el PC Linux con GPU. Pasos de instalación: experiments/kumo_instalacion.md.

    export KUMO_DIR=~/src/Kumo-TS/Kumo-Forecast        # repositorio de NVIDIA (contiene model.py)
    python experiments/kumo_runs.py prueba              # 2 semanas de pedido y 1 época: instalación y tiempos
    python experiments/kumo_mascara.py                  # ¿la máscara cambia algo frente al relleno a ceros?
    python experiments/kumo_runs.py parches             # ventanas sin parche completo: ¿previsión finita?
    python experiments/kumo_runs.py comprobar --incluir-sin-parche   # dos entrenamientos → ¿iguales?
    python experiments/kumo_runs.py congelado --incluir-sin-parche   # cabeza entrenada una vez
    python experiments/kumo_runs.py sistema --incluir-sin-parche     # cabeza reentrenada en cada lote

`--incluir-sin-parche` aplica la regla a priori (21-12-2026) para las ventanas sin ningún parche de 8
semanas completo, ventana a ventana: al entrenar, dentro si el modelo da previsión finita; al predecir,
todas dentro y las no finitas al respaldo del benchmark. Sin la opción, quedan todas fuera del
entrenamiento y con el respaldo del benchmark al predecir.

Resultados en experiments/cache/phase4/: kumo_parches.csv (recuento por tipo de ventana),
kumo_<variante>.parquet (formato de los clásicos),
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
from experiments.zoo.benchmark_fair import forecasts as benchmark_forecasts  # noqa: E402
from experiments.zoo.classical import CAL_WEEKS  # noqa: E402
from experiments.zoo.protocol import validation_weeks  # noqa: E402
from retail import config as C  # noqa: E402
from retail.pipeline import batches  # noqa: E402

OUT = hr.CACHE / "phase4"
VAL_START = validation_weeks()[0]
CAL_START = VAL_START - pd.Timedelta(weeks=1 + C.HORIZON - 1 + CAL_WEEKS - 1)   # como en phase1_runs.py


def environment() -> str:
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sin GPU"
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    return f"torch {torch.__version__} · CUDA {torch.version.cuda} · {gpu} · capacidad {cap}"


def parches(fe, mat) -> pd.DataFrame:
    """Cuántas ventanas hay de cada tipo, al entrenar (la cabeza del último lote, que ve todas las semanas
    de entrenamiento) y al predecir (2022 y lotes), y cuántas de las que no tienen ningún parche completo
    dan previsión finita con el modelo (encoder congelado y cabeza sin entrenar)."""
    head = kumo.KumoHead(kumo.KumoConfig()).build()
    expected = fe[["Store", "Product", "week"]]
    last_cutoff = max(b.start for b in batches())
    return pd.DataFrame([
        {"muestras": "entrenamiento",
         **kumo.census(head, mat, kumo.training_origins(mat, last_cutoff), expected, with_target=True)},
        {"muestras": "predicción",
         **kumo.census(head, mat, pd.date_range(CAL_START, C.STREAM_END, freq="7D"), expected, with_target=False)},
    ])


def main(args):
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    include = "--incluir-sin-parche" in args
    args = [a for a in args if a != "--incluir-sin-parche"]
    step = args[0]
    print(environment(), "· incluir ventanas sin parche completo:", include, flush=True)
    df, _ = harness.dataset()
    fe = lagged.build_features(df, 1)
    mat = kumo.demand_matrix(fe)
    expected = fe[["Store", "Product", "week"]]
    OUT.mkdir(parents=True, exist_ok=True)
    if step == "parches":
        res = parches(fe, mat)
        res.to_csv(OUT / "kumo_parches.csv", index=False)
        print(res.to_string(index=False))
    elif step == "prueba":
        cfg = kumo.KumoConfig(epochs=1, train_stride=8, include_no_full_patch=include)
        head = kumo.KumoHead(cfg).build()
        X, M, Y, _ = kumo.windows(mat, kumo.training_origins(mat, VAL_START, 8))
        X, M, Y, sel = kumo.select_training(head, X, M, Y, include)   # las mismas reglas que kumo.run
        print(sel)
        print(head.fit(X, M, Y))
        t0 = time.time()
        f, _ = kumo.forecast_table(head, mat, [VAL_START, C.STREAM_END], expected,
                                   benchmark_forecasts(fe, [VAL_START, C.STREAM_END]))
        print(f"previsión de 2 semanas de pedido: {time.time() - t0:.1f} s\n", f.describe().round(2))
    elif step == "comprobar":
        cfg = kumo.KumoConfig(epochs=1, train_stride=8, include_no_full_patch=include)
        X0, M0, Y0, _ = kumo.windows(mat, kumo.training_origins(mat, VAL_START, 8))
        res = []
        for _ in range(2):
            head = kumo.KumoHead(cfg).build()
            X, M, Y, _ = kumo.select_training(head, X0, M0, Y0, include)
            head.fit(X, M, Y, log=lambda *_: None)
            tab, _ = kumo.forecast_table(head, mat, [VAL_START], expected, benchmark_forecasts(fe, [VAL_START]),
                                         log=lambda *_: None)
            res.append(tab[["f1", "f2", "f3"]].to_numpy())
            del head
            torch.cuda.empty_cache()
        print(f"máx. |Δ| entre dos entrenamientos = {np.abs(res[0] - res[1]).max():.3g}")
    elif step in ("congelado", "sistema"):
        stats = []
        for label, origins, target in (
                ("entrenamiento (todo lo anterior al último lote)",
                 kumo.training_origins(mat, max(b.start for b in batches())), True),
                ("predicción (2022 y lotes)", list(pd.date_range(CAL_START, C.STREAM_END, freq="7D")), False)):
            _, M, _, _ = kumo.windows(mat, origins, with_target=target)
            stats.append({"muestras": label, "n": len(M), **mask_stats(M)})
        stats = pd.DataFrame(stats)
        stats.to_csv(OUT / f"kumo_{step}_mascara.csv", index=False)
        print(stats.round(2).to_string(index=False), flush=True)
        t0 = time.time()
        tab, trainings, fallbacks = kumo.run(fe, step, CAL_START, kumo.KumoConfig(include_no_full_patch=include))
        tab.to_parquet(OUT / f"kumo_{step}.parquet")
        pd.DataFrame(trainings).to_csv(OUT / f"kumo_{step}_entrenamientos.csv", index=False)
        fb = pd.DataFrame(fallbacks)
        fb.to_csv(OUT / f"kumo_{step}_respaldo.csv", index=False)
        print(fb.to_string(index=False), flush=True)
        print(f"kumo {step}: {tab['week'].nunique()} semanas de pedido en {time.time() - t0:.0f} s "
              f"({sum(t['seconds'] for t in trainings):.0f} s entrenando)")
    else:
        sys.exit(f"Paso desconocido: {step}")


if __name__ == "__main__":
    main(sys.argv[1:])
