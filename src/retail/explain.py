"""Explicabilidad con SHAP de los dos XGBoost del modelo híbrido (media Tweedie y cuantil del nivel objetivo:
config.QUANTILE_ALPHA; las versiones publicadas, que son las que explica el cuaderno 04, usaron 0,833).

Solo explica modelos ya entrenados: no cambia el entrenamiento, la política de pedidos ni la API.

Escalas:
- XGBoost Tweedie predice en escala logarítmica: prediccion = exp(base + suma de SHAP). Cada SHAP es un
  término que se suma en log, es decir, un *factor multiplicativo* exp(SHAP) sobre la demanda.
- XGBoost cuantílico (reg:quantileerror) predice en unidades: prediccion = base + suma de SHAP. Cada SHAP
  son unidades que suma o resta al nivel objetivo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import HIERARCHY

FAMILIES = {
    "Retardos": lambda c: c.startswith("lag_"),
    "Medias móviles y dispersión": lambda c: c.startswith("ma_") or c == "std_8",
    "Semanas sin ventas / sin stock": lambda c: c in ("zero_share_13", "oos_share_13"),
    "Prophet": lambda c: c.startswith("p_"),
    "Jerarquía de producto y tienda": lambda c: c in HIERARCHY,
    "Calendario y festivos": lambda c: c in ("weekofyear", "month") or c.startswith("is_"),
    "Antigüedad de la serie": lambda c: c == "age_weeks",
}


def family(col: str) -> str:
    for name, test in FAMILIES.items():
        if test(col):
            return name
    return "Otras"


def contribs(model, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """SHAP exactos de XGBoost (TreeSHAP nativo, pred_contribs). Devuelve (SHAP por fila y variable, base).
    La suma por fila más la base es la predicción en escala raw (log para Tweedie)."""
    d = xgb.DMatrix(X[model.features_], enable_categorical=True)
    c = model.get_booster().predict(d, pred_contribs=True)
    base = float(c[0, -1])
    return pd.DataFrame(c[:, :-1], columns=model.features_, index=X.index), base


def shap_values(model, X: pd.DataFrame, check_rows: int = 200, atol: float = 1e-3):
    """SHAP con shap.TreeExplainer, contrastados con pred_contribs de XGBoost en una muestra.

    Devuelve un shap.Explanation. Si TreeExplainer no admite el modelo (por ejemplo, divisiones sobre
    variables categóricas en algunas versiones), usa pred_contribs, que es el mismo algoritmo (TreeSHAP)
    implementado en XGBoost, y lo indica en `explanation.source`."""
    import shap

    Xf = X[model.features_]
    native, base = contribs(model, Xf)
    try:
        ex = shap.TreeExplainer(model)
        sv = ex(Xf)
        sv.data = _numeric(Xf)          # las categóricas, como código, para poder colorear los gráficos
        n = min(check_rows, len(Xf))
        diff = float(np.abs(sv.values[:n] - native.values[:n]).max())
        if diff > atol:
            raise ValueError(f"TreeExplainer y pred_contribs difieren en {diff:.2e}")
        sv.source = f"shap.TreeExplainer (coincide con pred_contribs: diferencia máxima {diff:.1e})"
        return sv
    except Exception as exc:  # noqa: BLE001 - se informa del motivo
        sv = shap.Explanation(values=native.values, base_values=np.full(len(Xf), base),
                              data=_numeric(Xf), feature_names=list(Xf.columns))
        sv.source = f"pred_contribs de XGBoost (TreeExplainer no disponible: {exc.__class__.__name__}: {exc})"
        return sv


def _numeric(X: pd.DataFrame) -> np.ndarray:
    """Valores para colorear los gráficos de SHAP: las categóricas pasan a su código."""
    out = X.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].cat.codes.astype(float)
    return out.to_numpy(dtype=float, na_value=np.nan)


def importance(values: pd.DataFrame | np.ndarray, columns: list[str] | None = None) -> pd.Series:
    """Importancia global: media de |SHAP| por variable, de mayor a menor."""
    v = values if isinstance(values, pd.DataFrame) else pd.DataFrame(values, columns=columns)
    return v.abs().mean().sort_values(ascending=False)


def family_importance(values: pd.DataFrame | np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
    """Media de |SHAP| sumada por familia de variables, y su peso sobre el total."""
    imp = importance(values, columns)
    fam = imp.groupby(imp.index.map(family)).sum().sort_values(ascending=False)
    return pd.DataFrame({"mean_abs_shap": fam, "share": fam / fam.sum()})
