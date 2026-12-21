"""API de previsión y reposición (FastAPI). Sirve el modelo @champion del registro de MLflow.

  GET  /health            estado y versión del modelo cargado
  POST /reload            vuelve a cargar @champion (lo llama el DAG vn2_despliegue)
  GET  /series            tiendas y productos disponibles, con su jerarquía
  GET  /forecast          demanda media prevista de una serie, semana a semana
  POST /order             pedido sugerido para una serie, dado su stock y lo que está en camino
  GET  /orders            nivel objetivo y previsión de todas las series para una semana
  POST /orders            pedido sugerido de muchas series a la vez, dado el stock de cada una (frontend)
  GET  /history           ventas históricas de una serie, con las semanas sin stock (frontend)

Las variables se calculan con el mismo código que en el entrenamiento (paquete retail). Como solo usan ventas
de hace 3 semanas o más, se puede prever hasta 3 semanas después del último dato (hasta el 24-06-2024).
Cada respuesta se registra en la tabla api_log de la base monitoring.
"""
import os
import sys
import threading
from contextlib import asynccontextmanager
from datetime import date

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.environ.get("PROJECT_DIR", "/app"), "src"))
from retail import config as C  # noqa: E402
from retail import db, registry  # noqa: E402
from retail.data import extend_future, load_clean  # noqa: E402
from retail.features import build_features  # noqa: E402
from retail.pipeline import model_input  # noqa: E402

_lock = threading.Lock()
_state: dict = {"model": None, "version": None, "cutoff": None, "fe": None, "clean": None}


def _features() -> pd.DataFrame:
    if _state["fe"] is None:
        _state["fe"] = build_features(extend_future(load_clean(), C.HORIZON))
    return _state["fe"]


def _clean() -> pd.DataFrame:
    if _state["clean"] is None:
        _state["clean"] = load_clean()
    return _state["clean"]


def _load_model() -> None:
    import mlflow
    v = mlflow.MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, "champion")
    model = registry.load("champion")
    with _lock:
        _state["model"], _state["version"], _state["cutoff"] = model, str(v.version), v.tags.get("cutoff")


def _model():
    if _state["model"] is None:
        try:
            _load_model()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"No hay modelo @champion disponible en MLflow: {exc}") from exc
    return _state["model"], _state["version"]


def _rows(week: pd.Timestamp, store: int | None = None, product: int | None = None) -> pd.DataFrame:
    fe = _features()
    if week.weekday() != 0:
        raise HTTPException(422, "La semana se indica con su lunes (p. ej. 2024-06-10)")
    r = fe[fe["week"] == week]
    if store is not None:
        r = r[(r["Store"].astype(int) == store) & (r["Product"].astype(int) == product)]
    if r.empty:
        last = fe["week"].max().date()
        raise HTTPException(404, f"Sin datos para esa serie y semana (semanas disponibles hasta {last})")
    return r


def _quantile_alpha() -> float:
    """Percentil del nivel objetivo del modelo cargado (de su meta.json). Con una versión sin quantile_alpha
    el nivel objetivo ya da error (registry.HybridDemandModel.predict)."""
    return round(float(_model()[0].unwrap_python_model().quantile_alpha), 3)


def _predict(rows: pd.DataFrame, kind: str) -> np.ndarray:
    model, _ = _model()
    return model.predict(model_input(rows, model.unwrap_python_model().features), params={"kind": kind})


def order_qty(target, position):
    """La política de pedidos, en un solo sitio: subir la posición de inventario hasta el nivel objetivo."""
    return np.maximum(0, np.round(np.asarray(target, float) - np.asarray(position, float))).astype(int)


def _log(endpoint: str, rows: pd.DataFrame, forecast, target=None, order=None) -> None:
    try:
        _, v = _model()
        n = len(rows)
        db.insert_df("api_log", pd.DataFrame({
            "endpoint": endpoint, "store": rows["Store"].astype(int).values,
            "product": rows["Product"].astype(int).values,
            "week": rows["week"].dt.date.values, "model_version": v, "forecast": forecast,
            "target_level": target if target is not None else [None] * n,
            "order_qty": order if order is not None else [None] * n}))
    except Exception as exc:  # noqa: BLE001  el registro nunca tumba una respuesta
        print(f"No se pudo registrar en api_log: {exc}")


@asynccontextmanager
async def lifespan(_app):
    _features()
    try:
        _load_model()
    except Exception as exc:  # noqa: BLE001  la API arranca aunque aún no haya champion
        print(f"Aún no hay @champion: {exc}")
    yield


app = FastAPI(title="VN2 · previsión y reposición", lifespan=lifespan,
              description="Demanda semanal y pedido sugerido por tienda y producto con el modelo @champion.")


@app.get("/health")
def health() -> dict:
    fe = _features()
    return {"status": "ok" if _state["model"] is not None else "sin_modelo", "model": registry.MODEL_NAME,
            "version": _state["version"], "trained_until": _state.get("cutoff"),
            "last_week_available": str(fe["week"].max().date())}


@app.post("/reload")
def reload() -> dict:
    old = _state["version"]
    _load_model()
    return {"previous_version": old, "version": _state["version"]}


@app.get("/series")
def series() -> list[dict]:
    fe = _features()
    s = fe.drop_duplicates(C.ID_COLS)[C.ID_COLS + C.HIERARCHY]
    return [{k.lower(): int(v) for k, v in row.items()} for row in s.to_dict("records")]


class WeekForecast(BaseModel):
    week: date
    demand: float = Field(description="Demanda media prevista (unidades)")


class ForecastResponse(BaseModel):
    store: int
    product: int
    model_version: str
    forecasts: list[WeekForecast]


@app.get("/forecast", response_model=ForecastResponse)
def forecast(store: int, product: int, week: date,
             horizon: int = Query(3, ge=1, le=8, description="Semanas a prever desde `week`")) -> ForecastResponse:
    weeks = pd.date_range(pd.Timestamp(week), periods=horizon, freq="7D")
    rows = pd.concat([_rows(w, store, product) for w in weeks])
    yhat = _predict(rows, "mean")
    _log("forecast", rows, yhat)
    return ForecastResponse(store=store, product=product, model_version=_model()[1],
                            forecasts=[WeekForecast(week=w.date(), demand=round(float(y), 2))
                                       for w, y in zip(rows["week"], yhat, strict=True)])


class OrderRequest(BaseModel):
    store: int
    product: int
    week: date = Field(description="Lunes de la semana antes de la cual se hace el pedido")
    on_hand: float = Field(ge=0, description="Stock en tienda al final de la semana anterior")
    in_transit_1: float = Field(0, ge=0, description="Pedido que llega al empezar esta semana")
    in_transit_2: float = Field(0, ge=0, description="Pedido que llega al empezar la semana siguiente")


class OrderResponse(BaseModel):
    store: int
    product: int
    week: date
    model_version: str
    demand_3w_mean: float = Field(description="Demanda media prevista para esta semana y las 2 siguientes")
    target_level: float = Field(description="Nivel objetivo: percentil quantile_alpha de la demanda de esta "
                                            "semana y las 2 siguientes")
    inventory_position: float
    order: int = Field(description="Unidades a pedir: llegan al empezar la semana week + 2")
    quantile_alpha: float = Field(description="Percentil del nivel objetivo con el que se entrenó el modelo")


@app.post("/order", response_model=OrderResponse)
def order(req: OrderRequest) -> OrderResponse:
    k = pd.Timestamp(req.week)
    rows = _rows(k, req.store, req.product)
    target = float(_predict(rows, "q_target")[0])
    weeks = [w for w in pd.date_range(k, periods=3, freq="7D") if w <= _features()["week"].max()]
    mean3 = float(sum(_predict(_rows(w, req.store, req.product), "mean")[0] for w in weeks))
    position = req.on_hand + req.in_transit_1 + req.in_transit_2
    qty = int(order_qty(target, position))
    _log("order", rows, [mean3], [target], [qty])
    return OrderResponse(store=req.store, product=req.product, week=req.week, model_version=_model()[1],
                         demand_3w_mean=round(mean3, 2), target_level=round(target, 2),
                         inventory_position=position, order=qty, quantile_alpha=_quantile_alpha())


@app.get("/orders")
def orders(week: date) -> dict:
    """Nivel objetivo y previsión de todas las series para una semana (sin stock: el pedido lo calcula quien
    conoce su inventario, p. ej. el frontend)."""
    rows = _rows(pd.Timestamp(week))
    target = _predict(rows, "q_target")
    mean = _predict(rows, "mean")
    _log("orders", rows, mean, target)
    out = rows[C.ID_COLS + C.HIERARCHY].astype(int).rename(columns=str.lower)
    out["demand_mean"] = [round(float(x), 2) for x in mean]
    out["target_level"] = [round(float(x), 2) for x in target]
    return {"week": str(week), "model_version": _model()[1], "series": out.to_dict("records")}


class Stock(BaseModel):
    store: int
    product: int
    on_hand: float = Field(ge=0)
    in_transit_1: float = Field(0, ge=0)
    in_transit_2: float = Field(0, ge=0)


class OrdersRequest(BaseModel):
    week: date
    stock: list[Stock] = Field(min_length=1)


@app.post("/orders")
def orders_with_stock(req: OrdersRequest) -> dict:
    """Pedido sugerido de muchas series a la vez. Series sin datos esa semana se ignoran."""
    rows = _rows(pd.Timestamp(req.week))
    st = pd.DataFrame([x.model_dump() for x in req.stock])
    keys = rows[C.ID_COLS].astype(int).rename(columns=str.lower).reset_index(drop=True)
    merged = keys.merge(st, on=["store", "product"], how="left", indicator=True)
    sel = (merged["_merge"] == "both").to_numpy()
    if not sel.any():
        raise HTTPException(404, "Ninguna de las series enviadas tiene datos esa semana")
    rows, merged = rows[sel], merged[sel].drop(columns="_merge").reset_index(drop=True)
    target = _predict(rows, "q_target")
    mean = _predict(rows, "mean")
    position = merged[["on_hand", "in_transit_1", "in_transit_2"]].sum(axis=1).to_numpy()
    qty = order_qty(target, position)
    _log("orders", rows, mean, target, qty)
    merged["inventory_position"] = position
    merged["demand_mean"] = np.round(mean.astype(float), 2)
    merged["target_level"] = np.round(target.astype(float), 2)
    merged["order"] = qty
    return {"week": str(req.week), "model_version": _model()[1], "quantile_alpha": _quantile_alpha(),
            "series": merged.to_dict("records")}


@app.get("/history")
def history(store: int, product: int) -> dict:
    """Ventas semanales de una serie. in_stock=False: hubo rotura y la demanda real es desconocida (censurada)."""
    d = _clean()
    d = d[(d["Store"] == store) & (d["Product"] == product)]
    if d.empty:
        raise HTTPException(404, "Serie no encontrada")
    out = pd.DataFrame({"week": d["week"].dt.date.astype(str), "sales": d["sales"].astype(float),
                        "in_stock": d["in_stock"].astype(object).where(d["in_stock"].notna(), None)})
    return {"store": store, "product": product, "weeks": out.to_dict("records")}
