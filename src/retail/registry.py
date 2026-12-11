"""Registro del modelo híbrido en MLflow como un único modelo pyfunc.

El modelo registrado lleva dentro el XGBoost y los componentes de Prophet ya calculados para todas las
semanas que puede necesitar. Así la API solo necesita MLflow, pandas y XGBoost: no carga Prophet ni Stan.
"""
import json
import os
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from .config import HIERARCHY

MODEL_NAME = os.environ.get("MODEL_NAME", "vn2-demand")
EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "vn2-demand")
PKG_DIR = Path(__file__).resolve().parent


class HybridDemandModel(mlflow.pyfunc.PythonModel):
    """Entrada: filas con `week`, la jerarquía y las variables del cuaderno 02. Salida: demanda prevista.

    El objeto se guarda sin estado (__getstate__): MLflow lo serializa con cloudpickle y, si guardara
    el DataFrame de componentes, solo se podría cargar con la misma versión de pandas y Python.
    Todo lo que necesita lo lee de los artefactos en load_context.
    """

    def __getstate__(self):
        return {}

    def load_context(self, context):
        import xgboost as xgb
        self.model = xgb.XGBRegressor()
        self.model.load_model(context.artifacts["xgb"])
        self.comp = pd.read_csv(context.artifacts["prophet_components"], parse_dates=["week"])
        meta = json.loads(Path(context.artifacts["meta"]).read_text())
        self.features = meta["features"]
        self.categories = meta["categories"]

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        from retail.hybrid import add_prophet_features
        df = model_input.copy()
        df["week"] = pd.to_datetime(df["week"])
        for c, cats in self.categories.items():
            df[c] = pd.Categorical(df[c], categories=cats)
        fx = add_prophet_features(df, self.comp)
        return np.clip(self.model.predict(fx[self.features]), 0, None)


def log_hybrid(model, comp: pd.DataFrame, train: pd.DataFrame, *, cutoff: pd.Timestamp,
               metrics: dict | None = None, params: dict | None = None, tags: dict | None = None,
               aliases: tuple[str, ...] = (), version_tags: dict | None = None) -> str:
    """Registra el modelo en MLflow, le pone los alias indicados y devuelve su versión."""
    mlflow.set_experiment(EXPERIMENT)
    categories = {c: train[c].cat.categories.tolist() for c in HIERARCHY if c in train}
    example = train[["week", *HIERARCHY, *[f for f in model.features_ if f not in HIERARCHY
                                           and not f.startswith("p_")]]].tail(5)
    with tempfile.TemporaryDirectory() as tmp, mlflow.start_run(run_name=f"hybrid-{cutoff.date()}") as run:
        tmp = Path(tmp)
        model.save_model(tmp / "xgb.json")
        comp.to_csv(tmp / "prophet_components.csv", index=False)
        (tmp / "meta.json").write_text(json.dumps({"features": model.features_, "categories": categories,
                                                   "cutoff": str(cutoff.date())}, default=int))
        mlflow.log_params({"cutoff": str(cutoff.date()), "n_train_rows": len(train), **(params or {})})
        mlflow.log_metrics(metrics or {})
        mlflow.set_tags(tags or {})
        info = mlflow.pyfunc.log_model(
            name="hybrid",
            python_model=HybridDemandModel(),
            artifacts={k: str(tmp / f) for k, f in
                       [("xgb", "xgb.json"), ("prophet_components", "prophet_components.csv"), ("meta", "meta.json")]},
            code_paths=[str(PKG_DIR)],
            input_example=to_api_input(example),
            pip_requirements=["pandas", "numpy", "scikit-learn", f"xgboost=={__import__('xgboost').__version__}"],
            registered_model_name=MODEL_NAME,
        )
    version = str(info.registered_model_version)
    client = mlflow.MlflowClient()
    for k, v in {"cutoff": str(cutoff.date()), **(version_tags or {})}.items():
        client.set_model_version_tag(MODEL_NAME, version, k, v)
    for a in aliases:
        client.set_registered_model_alias(MODEL_NAME, a, version)
    return version


def to_api_input(df: pd.DataFrame) -> pd.DataFrame:
    """Formato de entrada del modelo registrado: fecha como texto y jerarquía como enteros (sin categorías)."""
    out = df.copy()
    out["week"] = pd.to_datetime(out["week"]).dt.strftime("%Y-%m-%d")
    for c in HIERARCHY:
        if c in out:
            out[c] = out[c].astype(int)
    return out


def load(alias: str = "champion"):
    return mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{alias}")
