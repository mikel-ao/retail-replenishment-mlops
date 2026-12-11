"""Carga, formato largo y limpieza de los datos de VN2."""
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, HIERARCHY, ID_COLS, STREAM_END


def _one(data_dir: Path, pattern: str) -> Path:
    files = sorted(Path(data_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No hay ningún fichero '{pattern}' en {data_dir}")
    return files[-1]


def load_raw(data_dir: Path = DATA_DIR):
    """Ventas (histórico completo de la semana 8), indicador de stock y jerarquía, en formato ancho."""
    sales = pd.read_csv(_one(data_dir, "Week 8*Sales.csv"))
    stock = pd.read_csv(_one(data_dir, "*In Stock.csv"))
    master = pd.read_csv(_one(data_dir, "*Master.csv"))
    return sales, stock, master


def to_long(sales_w: pd.DataFrame, stock_w: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Una fila por serie y semana, con ventas, indicador de stock y jerarquía."""
    sales = sales_w.melt(id_vars=ID_COLS, var_name="week", value_name="sales")
    stock = stock_w.melt(id_vars=ID_COLS, var_name="week", value_name="in_stock")
    for d in (sales, stock):
        d["week"] = pd.to_datetime(d["week"])
    df = sales.merge(stock, on=ID_COLS + ["week"], how="left").merge(master, on=ID_COLS, how="left")
    df["in_stock"] = df["in_stock"].astype("boolean")
    return df.sort_values(ID_COLS + ["week"]).reset_index(drop=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica las decisiones del EDA.

    - Después de STREAM_END el indicador de stock no es fiable (0 % de roturas exacto): pasa a desconocido.
    - Se quitan las semanas anteriores a la primera venta de cada serie (producto aún no a la venta).
    - `demand_obs`: la venta solo cuando hubo stock; si no, desconocida (NaN). Es la demanda observable.
    """
    df = df.copy()
    df.loc[df["week"] > STREAM_END, "in_stock"] = pd.NA
    first_sale = df[df["sales"] > 0].groupby(ID_COLS)["week"].min().rename("first_sale")
    df = df.merge(first_sale, on=ID_COLS, how="inner")
    df = df[df["week"] >= df["first_sale"]].drop(columns="first_sale")
    df["demand_obs"] = df["sales"].where(df["in_stock"].fillna(True).astype(bool))
    return df.reset_index(drop=True)


def load_clean(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return clean(to_long(*load_raw(data_dir)))


def aggregate_demand(df: pd.DataFrame, level: str = "DepartmentGroup") -> pd.DataFrame:
    """Demanda semanal por grupo, corregida de roturas.

    Venta media de las series con stock × número de series activas. Así una semana con muchas
    roturas no aparece como caída de demanda. Devuelve columnas: level, week, sales_raw, demand.
    """
    g = df.groupby([level, "week"])
    out = pd.DataFrame({
        "sales_raw": g["sales"].sum(),
        "n_active": g["sales"].size(),
        "mean_in_stock": g["demand_obs"].mean(),
    }).reset_index()
    out["demand"] = out["mean_in_stock"] * out["n_active"]
    return out[[level, "week", "sales_raw", "demand"]]


def extend_future(df: pd.DataFrame, n_weeks: int) -> pd.DataFrame:
    """Añade `n_weeks` semanas sin ventas después de la última, para todas las series. Con variables que
    solo usan t-3 o antes, se puede prever hasta 3 semanas más allá del último dato."""
    last = df["week"].max()
    series = df.drop_duplicates(ID_COLS)[ID_COLS + [c for c in df.columns if c in HIERARCHY]]
    future = [series.assign(week=last + pd.Timedelta(weeks=k), sales=float("nan"), in_stock=pd.NA,
                            demand_obs=float("nan")) for k in range(1, n_weeks + 1)]
    out = pd.concat([df, *future], ignore_index=True)
    out["in_stock"] = out["in_stock"].astype("boolean")
    return out.sort_values(ID_COLS + ["week"]).reset_index(drop=True)
