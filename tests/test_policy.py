"""El simulador de src/retail/policy.py aplica las mismas reglas que el oficial de VN2:
con los 6 pedidos del benchmark oficial tiene que dar su resultado, 4.334,0 €."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail import policy  # noqa: E402
from retail.config import DATA_DIR  # noqa: E402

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
