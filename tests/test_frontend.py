"""Lógica del frontend: lectura del estado de inventario y riesgo de rotura."""
import io

import pandas as pd
import pytest

from logic import add_risk, read_state
from retail.config import DATA_DIR


def test_reads_vn2_initial_state():
    s = read_state(DATA_DIR / "Week 0 - 2024-04-08 - Initial State.csv")
    assert len(s) == 599 and list(s.columns) == ["store", "product", "on_hand", "in_transit_1", "in_transit_2"]


def test_rejects_wrong_csv():
    with pytest.raises(ValueError, match="Faltan columnas"):
        read_state(io.StringIO("Store,Product\n0,1\n"))


def test_risk_is_coverage_vs_lead_time():
    df = pd.DataFrame({"inventory_position": [1, 5, 10, 0], "demand_mean": [1, 2, 2, 0]})
    out = add_risk(df).set_index("inventory_position")
    # 1 sem. → Alto (el pedido llega en 2); 2,5 → Medio; 5 → Bajo; demanda 0 y stock 0 → cobertura 0 → Alto
    assert out["risk"].to_dict() == {1: "Alto", 0: "Alto", 5: "Medio", 10: "Bajo"}
    assert out["risk"].iloc[0] == "Alto"
