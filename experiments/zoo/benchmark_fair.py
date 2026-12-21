"""El benchmark de VN2 con las mismas oportunidades que el híbrido: decisiones tomadas en la validación de
2022 y fijadas antes de mirar los 17 lotes.

1. Semanas de cobertura: el benchmark pide hasta `coverage` semanas de previsión (4 en VN2). Se elige
   en la rejilla 2-6 por coste de validación.
2. Percentil sobre su previsión: su previsión semanal (media móvil desestacionalizada de 13 semanas ×
   factor de cada semana) pasa por el mismo tratamiento que los clásicos de la fase 1 (classical.py):
   residuos empíricos recientes, método de agregación por calibración y percentil por coste de validación.

En la validación los factores estacionales solo usan datos anteriores a su primera semana (10-10-2022);
en los lotes, los del benchmark publicado (anteriores al 02-01-2023). Información: hasta t-1.
"""

import pandas as pd

from retail import config as C

from . import hybrid_replay as hr
from . import validation as V
from .protocol import CONTEXT_LAG, validation_weeks

COVERAGE_GRID = (2, 3, 4, 5, 6)


def val_start() -> pd.Timestamp:
    return validation_weeks()[0]


def coverage_validation(df, fe) -> pd.DataFrame:
    """Coste de validación del benchmark para cada número de semanas de cobertura."""
    rows = {}
    for c in COVERAGE_GRID:
        m = hr.Benchmark(df, info_lag=CONTEXT_LAG, coverage=c, season_end=val_start())
        S = m.target_levels(fe, validation_weeks())["S"]
        rows[c] = V.cost_summary(S, df, fe)
    return pd.DataFrame(rows).T.rename_axis("semanas de cobertura")


def forecasts(df, origins) -> pd.DataFrame:
    """Previsión del benchmark de las semanas t, t+1, t+2 para cada semana de pedido, en el formato de
    classical.forecast_origins (Store, Product, week, f1, f2, f3, seconds)."""
    out = []
    origins = list(origins)
    for season_end, ws in ((val_start(), [o for o in origins if o < C.STREAM_START]),
                           (C.STREAM_START, [o for o in origins if o >= C.STREAM_START])):
        if not ws:
            continue
        _, _, steps = hr.benchmark_levels(df, ws, CONTEXT_LAG, season_end=season_end, steps=C.HORIZON)
        long = [m.rename_axis(columns="week").stack().rename(f"f{h + 1}") for h, m in enumerate(steps)]
        out.append(pd.concat(long, axis=1).reset_index())
    res = pd.concat(out, ignore_index=True)
    for c in C.ID_COLS:
        res[c] = res[c].astype(int)
    res["seconds"] = 0.0
    return res[C.ID_COLS + ["week", "f1", "f2", "f3", "seconds"]]


