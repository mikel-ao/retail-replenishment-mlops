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

from .config import CRITICAL_RATIO, HIERARCHY

# Las versiones registradas antes de guardar quantile_alpha (v1-v10, las publicadas) se entrenaron todas
# con el ratio crítico. Su nivel objetivo solo se pide con kind="q_target_legacy": con "q_target" es un
# error, para que una versión antigua no se use sin querer como si tuviera el percentil actual.
LEGACY_QUANTILE_ALPHA = CRITICAL_RATIO
KINDS = ("mean", "q_target", "q_target_legacy")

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
        self.q_model = None
        if "xgb_q" in context.artifacts:
            self.q_model = xgb.XGBRegressor()
            self.q_model.load_model(context.artifacts["xgb_q"])
        self.comp = pd.read_csv(context.artifacts["prophet_components"], parse_dates=["week"])
        meta = json.loads(Path(context.artifacts["meta"]).read_text())
        self.features = meta["features"]
        self.categories = meta["categories"]
        self.legacy = "quantile_alpha" not in meta           # registrada antes de guardar el percentil
        self.quantile_alpha = None
        if self.q_model is not None:
            self.quantile_alpha = LEGACY_QUANTILE_ALPHA if self.legacy else meta["quantile_alpha"]

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        """kind="mean": demanda media de la semana (por defecto).
        kind="q_target": nivel objetivo, el percentil `quantile_alpha` de la demanda acumulada de esa semana
        y las 2 siguientes (para pedir). Error si la versión no guardó quantile_alpha (v1-v10).
        kind="q_target_legacy": lo mismo, solo para esas versiones antiguas (percentil 0,833).
        Cualquier otro valor es un error: así un nombre antiguo («q83») no devuelve la media sin avisar."""
        kind = (params or {}).get("kind", "mean")
        if kind not in KINDS:
            raise ValueError(f"kind={kind!r} no existe: usa uno de {KINDS}")
        if kind == "q_target" and self.legacy:
            raise ValueError("Esta versión se registró sin quantile_alpha (percentil 0,833, anterior a "
                             "config.QUANTILE_ALPHA): kind='q_target' no vale; usa 'q_target_legacy' a propósito")
        if kind == "q_target_legacy" and not self.legacy:
            raise ValueError("kind='q_target_legacy' es solo para versiones sin quantile_alpha; usa 'q_target'")
        from retail.hybrid import add_prophet_features
        df = model_input.copy()
        df["week"] = pd.to_datetime(df["week"])
        for c, cats in self.categories.items():
            df[c] = pd.Categorical(df[c], categories=cats)
        fx = add_prophet_features(df, self.comp)
        model = self.model if kind == "mean" else self.q_model
        if model is None:
            raise ValueError("Este modelo no tiene modelo cuantílico")
        return np.clip(model.predict(fx[self.features]), 0, None)


def log_hybrid(model, comp: pd.DataFrame, train: pd.DataFrame, *, cutoff: pd.Timestamp, q_model=None,
               metrics: dict | None = None, params: dict | None = None, tags: dict | None = None,
               aliases: tuple[str, ...] = (), version_tags: dict | None = None) -> str:
    """Registra el modelo en MLflow, le pone los alias indicados y devuelve su versión. Con `q_model`, su
    percentil (quantile_alpha) se guarda como parámetro del run y en meta.json."""
    mlflow.set_experiment(EXPERIMENT)
    alpha = None if q_model is None else float(q_model.get_params()["quantile_alpha"])
    categories = {c: train[c].cat.categories.tolist() for c in HIERARCHY if c in train}
    example = train[["week", *HIERARCHY, *[f for f in model.features_ if f not in HIERARCHY
                                           and not f.startswith("p_")]]].tail(5)
    with tempfile.TemporaryDirectory() as tmp, mlflow.start_run(run_name=f"hybrid-{cutoff.date()}"):
        tmp = Path(tmp)
        model.save_model(tmp / "xgb.json")
        files = [("xgb", "xgb.json"), ("prophet_components", "prophet_components.csv"), ("meta", "meta.json")]
        if q_model is not None:
            q_model.save_model(tmp / "xgb_q.json")
            files.append(("xgb_q", "xgb_q.json"))
        comp.to_csv(tmp / "prophet_components.csv", index=False)
        meta = {"features": model.features_, "categories": categories, "cutoff": str(cutoff.date())}
        if alpha is not None:
            meta["quantile_alpha"] = alpha
        (tmp / "meta.json").write_text(json.dumps(meta, default=int))
        mlflow.log_params({"cutoff": str(cutoff.date()), "n_train_rows": len(train), **(params or {}),
                           **({"quantile_alpha": alpha} if alpha is not None else {})})
        mlflow.log_metrics(metrics or {})
        mlflow.set_tags(tags or {})
        info = mlflow.pyfunc.log_model(
            name="hybrid",
            python_model=HybridDemandModel(),
            artifacts={k: str(tmp / f) for k, f in files},
            code_paths=[str(PKG_DIR)],
            signature=mlflow.models.infer_signature(
                to_api_input(example), np.zeros(len(example)), params={"kind": "mean"}),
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


CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", Path(tempfile.gettempdir()) / "vn2-model-cache"))


def load_version(version: str | int, retries: int = 4):
    """Carga una versión del registro. Se descarga una sola vez a una caché local: las versiones no cambian,
    y descargar cada vez satura el servidor de MLflow (cada modelo son ~25 ficheros a través de MinIO).
    Si la descarga se corta, se reintenta."""
    import shutil
    import time

    from mlflow.artifacts import download_artifacts

    path = CACHE_DIR / MODEL_NAME / str(version)
    if not (path / "MLmodel").exists():
        for attempt in range(1, retries + 1):
            tmp = path.with_name(f"{path.name}.tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            try:
                download_artifacts(artifact_uri=f"models:/{MODEL_NAME}/{version}", dst_path=str(tmp))
                shutil.rmtree(path, ignore_errors=True)
                tmp.rename(path)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == retries:
                    raise
                print(f"Descarga de v{version} cortada ({exc.__class__.__name__}); reintento {attempt}/{retries - 1}")
                time.sleep(5 * attempt)
    return mlflow.pyfunc.load_model(str(path))


def load(alias: str = "champion"):
    """Carga la versión a la que apunta el alias (@champion o @frozen)."""
    v = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, alias)
    return load_version(v.version)
