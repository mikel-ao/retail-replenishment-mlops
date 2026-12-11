"""El simulador de src/retail/policy.py aplica las mismas reglas que el oficial de VN2:
con los 6 pedidos del benchmark oficial tiene que dar su resultado, 4.334,0 €."""
from pathlib import Path

import numpy as np
import pandas as pd

from retail import policy
from retail.config import DATA_DIR

ROOT = Path(__file__).resolve().parents[1]

WEEK_0 = pd.Timestamp("2024-04-08")


def test_matches_official_benchmark():
    idx = ["Store", "Product"]
    sales = pd.read_csv(next(DATA_DIR.glob("Week 8*Sales.csv"))).set_index(idx)
    init = pd.read_csv(next(DATA_DIR.glob("Week 0*Initial State.csv"))).set_index(idx).reindex(sales.index)
    weeks = [(WEEK_0 + pd.Timedelta(weeks=k)).strftime("%Y-%m-%d") for k in range(1, 9)]
    folder = ROOT / "vendor" / "vn2"
    bench = next(p for p in folder.iterdir() if p.name.lower() == "benchmark") / "Orders - vn2_benchmark"
    orders = pd.DataFrame(0.0, index=sales.index, columns=weeks)
    for k in range(1, 7):
        o = pd.read_csv(next(bench.glob(f"Week {k} -*Order.csv"))).set_index(idx).reindex(sales.index)
        orders[weeks[k - 1]] = o.iloc[:, 0].astype(float)
    state = {"E": init["End Inventory"].values, "T1": init["In Transit W+1"].values,
             "T2": init["In Transit W+2"].values}
    w = policy.simulate(sales[weeks], None, state, orders=orders)
    assert round(w["cost"].iloc[:2].sum(), 1) == 913.8      # semanas 1-2 (preparación)
    assert round(w["cost"].iloc[2:].sum(), 1) == 4334.0     # semanas 3-8: el resultado oficial


def test_order_up_to_rules():
    """Una serie, 4 semanas: el pedido llega a las 2 semanas y la venta no servida se pierde."""
    weeks = pd.date_range("2024-01-01", periods=4, freq="7D")
    demand = pd.DataFrame([[5, 5, 5, 5]], columns=weeks, dtype=float)
    target = pd.DataFrame([[12, 12, 12, 12]], columns=weeks, dtype=float)
    w = policy.simulate(demand, target, {"E": np.array([4.0]), "T1": np.array([0.0]), "T2": np.array([0.0])})
    # Semana 1: pide 8 (12 - 4), vende 4 de 5 → 1 perdida, 0 en estantería
    assert w.loc[0, "lost"] == 1 and w.loc[0, "end_inventory"] == 0
    # Semana 3: llega el pedido de la semana 1 (8 uds.), vende 5 → quedan 3 a 0,2 €
    assert w.loc[2, "sales"] == 5 and w.loc[2, "holding"] == 3 * 0.2
