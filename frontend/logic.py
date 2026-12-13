"""Lógica del frontend que no depende de Streamlit (se puede testear)."""
import pandas as pd

STATE_COLS = {"Store": "store", "Product": "product", "End Inventory": "on_hand",
              "In Transit W+1": "in_transit_1", "In Transit W+2": "in_transit_2"}


def read_state(f) -> pd.DataFrame:
    """Estado del inventario con el formato de VN2 (Store, Product, End Inventory, In Transit W+1, W+2)."""
    df = pd.read_csv(f)
    missing = set(STATE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {', '.join(sorted(missing))}")
    df = df[list(STATE_COLS)].rename(columns=STATE_COLS)
    return df.fillna(0).astype({"store": int, "product": int})


def add_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Cobertura = semanas que aguanta la posición de inventario al ritmo de demanda previsto.

    El pedido de hoy llega dentro de 2 semanas: si la cobertura es menor que 2, la rotura ya no se puede
    evitar con este pedido (habría que hacer un pedido urgente o mover stock entre tiendas).
    """
    out = df.copy()
    rate = out["demand_mean"].clip(lower=0.01)
    out["coverage_weeks"] = (out["inventory_position"] / rate).round(1)
    out["risk"] = pd.cut(out["coverage_weeks"], [-1, 2, 3, float("inf")], right=False,
                         labels=["Alto", "Medio", "Bajo"]).astype(str)
    order = {"Alto": 0, "Medio": 1, "Bajo": 2}
    return out.sort_values(["risk", "coverage_weeks"], key=lambda s: s.map(order) if s.name == "risk" else s)
