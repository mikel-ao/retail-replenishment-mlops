"""La API con un modelo falso (en la CI no hay MLflow)."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main


class FakeModel:
    class _Py:
        features = ["lag_3", "ma_13"]
        quantile_alpha = 0.65

    def unwrap_python_model(self):
        return self._Py()

    def predict(self, x, params=None):
        return np.full(len(x), 10.0 if (params or {}).get("kind") == "q_target" else 2.0)


@pytest.fixture
def client():
    main._state.update(model=FakeModel(), version="7")
    return TestClient(main.app)          # sin "with": no se ejecuta el arranque (no hay MLflow)


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["version"] == "7" and r["last_week_available"] == "2024-06-24"


def test_order(client):
    s = client.get("/series").json()[0]
    r = client.post("/order", json={"store": s["store"], "product": s["product"], "week": "2024-06-10",
                                    "on_hand": 3, "in_transit_1": 1, "in_transit_2": 0}).json()
    assert r["target_level"] == 10 and r["inventory_position"] == 4 and r["order"] == 6
    assert r["demand_3w_mean"] == 6 and r["model_version"] == "7" and r["quantile_alpha"] == 0.65


def test_rejects_bad_requests(client):
    s = client.get("/series").json()[0]
    q = {"store": s["store"], "product": s["product"]}
    assert client.get("/forecast", params={**q, "week": "2024-06-11"}).status_code == 422   # no es lunes
    assert client.get("/forecast", params={**q, "week": "2024-07-01"}).status_code == 404   # fuera de rango
    assert client.post("/order", json={**q, "week": "2024-06-10", "on_hand": -1}).status_code == 422


def test_503_without_model(monkeypatch):
    main._state.update(model=None, version=None)
    monkeypatch.setattr(main, "_load_model", lambda: (_ for _ in ()).throw(RuntimeError("sin @champion")))
    s = TestClient(main.app).get("/series").json()[0]
    r = TestClient(main.app).get("/forecast", params={"store": s["store"], "product": s["product"],
                                                      "week": "2024-06-10"})
    assert r.status_code == 503


def test_order_policy_never_negative():
    assert main.order_qty([10, 3, 5.6], [4, 8, 0]).tolist() == [6, 0, 6]


def test_orders_with_stock(client):
    s = client.get("/series").json()[:3]
    stock = [{"store": x["store"], "product": x["product"], "on_hand": i, "in_transit_1": 1} for i, x in
             enumerate(s)] + [{"store": 999, "product": 999, "on_hand": 0}]           # serie inexistente: se ignora
    r = client.post("/orders", json={"week": "2024-06-10", "stock": stock}).json()
    assert [x["order"] for x in r["series"]] == [9, 8, 7]                          # 10 - (stock + 1)
    assert r["model_version"] == "7" and len(r["series"]) == 3 and r["quantile_alpha"] == 0.65


def test_history_marks_stockouts(client):
    s = client.get("/series").json()[0]
    w = client.get("/history", params={"store": s["store"], "product": s["product"]}).json()["weeks"]
    assert w[-1]["week"] == "2024-06-03"
    assert {x["in_stock"] for x in w} <= {True, False, None}
    assert client.get("/history", params={"store": 999, "product": 999}).status_code == 404
