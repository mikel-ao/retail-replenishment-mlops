"""Métricas de previsión, calculadas solo en las semanas con stock (donde la venta es la demanda)."""
import numpy as np
import pandas as pd


def _mask(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = ~np.isnan(y) & ~np.isnan(yhat)
    return y[m], yhat[m]


def wape(y, yhat) -> float:
    """Error absoluto total / unidades vendidas. 0,40 = nos equivocamos en un 40 % de lo vendido."""
    y, yhat = _mask(y, yhat)
    return float(np.abs(y - yhat).sum() / y.sum())


def bias(y, yhat) -> float:
    """(previsto - real) / real. Positivo = el modelo prevé de más."""
    y, yhat = _mask(y, yhat)
    return float((yhat - y).sum() / y.sum())


def mae(y, yhat) -> float:
    y, yhat = _mask(y, yhat)
    return float(np.abs(y - yhat).mean())


def report(y, yhat) -> pd.Series:
    return pd.Series({"wape": wape(y, yhat), "bias": bias(y, yhat), "mae": mae(y, yhat)})
