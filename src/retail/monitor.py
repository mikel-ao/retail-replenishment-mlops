"""Monitorización de cada lote: calidad del dato, rendimiento, data drift y decisión.

El drift lo calcula Evidently (ValueDrift con distancia de Jensen-Shannon), igual que en la práctica de
taxis. Cada lote deja un run en el experimento de monitorización de MLflow con el informe HTML.
"""
import os
import tempfile

import numpy as np
import pandas as pd

from . import config as C
from .metrics import bias, wape

os.environ.setdefault("EVIDENTLY_DISABLE_TELEMETRY", "1")

# Variables que vigila el drift: nivel de demanda, intermitencia, roturas y la propia predicción
DRIFT_COLUMNS = ["ma_4", "ma_13", "zero_share_13", "oos_share_13", "p_yhat_ratio", "prediction"]


def quality_report(batch: pd.DataFrame, n_series: int, weeks: list) -> dict:
    """Puerta de calidad: con datos rotos no se mide ni se reentrena."""
    problems = []
    if batch["week"].nunique() != len(weeks):
        problems.append(f"semanas: {batch['week'].nunique()} de {len(weeks)}")
    if batch["sales"].isna().any():
        problems.append(f"ventas nulas: {int(batch['sales'].isna().sum())}")
    if (batch["sales"] < 0).any():
        problems.append(f"ventas negativas: {int((batch['sales'] < 0).sum())}")
    if batch["in_stock"].isna().any():
        problems.append("indicador de stock desconocido")
    missing = n_series * len(weeks) - len(batch)
    if missing > 0.02 * n_series * len(weeks):
        problems.append(f"faltan {missing} filas")
    return {"n_rows": int(len(batch)), "quality_ok": not problems, "quality_problems": "; ".join(problems) or None,
            "pct_oos": float((~batch["in_stock"].fillna(True).astype(bool)).mean())}


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame):
    """Distancia de Jensen-Shannon por columna (de 0 a ~0,83 con log natural). Devuelve (dict, snapshot)."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    ref = ref[DRIFT_COLUMNS].astype(float).dropna()
    cur = cur[DRIFT_COLUMNS].astype(float).dropna()
    definition = DataDefinition(numerical_columns=DRIFT_COLUMNS)
    report = Report([ValueDrift(column=c, method="jensenshannon", threshold=C.DRIFT_THRESHOLD, nbinsx=20)
                     for c in DRIFT_COLUMNS])
    snap = report.run(Dataset.from_pandas(cur, data_definition=definition),
                      Dataset.from_pandas(ref, data_definition=definition))
    return {m["config"]["column"]: float(m["value"]) for m in snap.dict()["metrics"]}, snap


def performance(cur: pd.DataFrame) -> dict:
    """WAPE y sesgo en las semanas con stock (donde la venta es la demanda)."""
    return {"wape": wape(cur["demand_obs"], cur["prediction"]),
            "bias": bias(cur["demand_obs"], cur["prediction"]),
            "wape_frozen": wape(cur["demand_obs"], cur["prediction_frozen"])}


def decide(quality_ok: bool, wape_ratio: float | None, drift_share: float | None) -> str:
    """La calidad es una puerta: con datos rotos NO se reentrena."""
    if not quality_ok:
        return "quality_alert"
    if wape_ratio is not None and wape_ratio > C.WAPE_MAX_RATIO:
        return "retrain_performance"
    if drift_share is not None and drift_share >= C.DRIFT_MAX_SHARE:
        return "retrain_drift"
    return "ok"


def log_to_mlflow(m: dict, drift: dict | None = None, snapshot=None) -> None:
    """Un run por lote en el experimento de monitorización. Si falla, la monitorización sigue."""
    try:
        import mlflow
        mlflow.set_experiment(C.MONITORING_EXPERIMENT)
        with mlflow.start_run(run_name=f"lote-{m['batch']:02d}-{m['batch_start']}"):
            mlflow.set_tags({"batch": m["batch"], "decision": m["decision"],
                             "model_version": str(m["model_version"]), "quality_ok": str(m["quality_ok"])})
            nums = {k: float(v) for k, v in m.items()
                    if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) and v is not None}
            nums.update({f"js_{k}": v for k, v in (drift or {}).items()})
            mlflow.log_metrics(nums)
            if snapshot is not None:
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, f"evidently_lote_{m['batch']:02d}.html")
                    snapshot.save_html(path)
                    mlflow.log_artifact(path, artifact_path="evidently")
    except Exception as exc:  # noqa: BLE001
        print(f"No se pudo registrar la monitorización en MLflow: {exc}")
