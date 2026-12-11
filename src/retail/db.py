"""Base de datos de monitorización. SQLAlchemy: PostgreSQL en el stack, SQLite para pruebas locales.

Las tablas son las mismas que crea postgres-init/init.sql; aquí se crean solo si no existen.
"""
import pandas as pd
import sqlalchemy as sa

from .config import MONITORING_DB_URI

meta = sa.MetaData()
sa.Table("predictions", meta,
         sa.Column("id", sa.BigInteger().with_variant(sa.Integer, "sqlite"), primary_key=True, autoincrement=True),
         sa.Column("ts", sa.DateTime(timezone=True), server_default=sa.func.now()),
         sa.Column("batch", sa.Integer), sa.Column("week", sa.Date), sa.Column("store", sa.Integer),
         sa.Column("product", sa.Integer), sa.Column("model", sa.Text), sa.Column("model_version", sa.Text),
         sa.Column("yhat", sa.Float))
sa.Table("actuals", meta,
         sa.Column("week", sa.Date, primary_key=True), sa.Column("store", sa.Integer, primary_key=True),
         sa.Column("product", sa.Integer, primary_key=True), sa.Column("sales", sa.Float),
         sa.Column("in_stock", sa.Boolean))
sa.Table("batch_metrics", meta,
         sa.Column("batch", sa.Integer, primary_key=True), sa.Column("batch_start", sa.Date),
         sa.Column("batch_end", sa.Date), sa.Column("n_rows", sa.Integer), sa.Column("quality_ok", sa.Boolean),
         sa.Column("quality_problems", sa.Text), sa.Column("pct_oos", sa.Float), sa.Column("wape", sa.Float),
         sa.Column("wape_ref", sa.Float), sa.Column("wape_ratio", sa.Float), sa.Column("bias", sa.Float),
         sa.Column("wape_frozen", sa.Float), sa.Column("drift_share", sa.Float), sa.Column("drift_pred", sa.Boolean),
         sa.Column("cost_champion", sa.Float), sa.Column("cost_frozen", sa.Float),
         sa.Column("model_version", sa.Text), sa.Column("decision", sa.Text),
         sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()))
sa.Table("model_events", meta,
         sa.Column("id", sa.BigInteger().with_variant(sa.Integer, "sqlite"), primary_key=True, autoincrement=True),
         sa.Column("ts", sa.DateTime(timezone=True), server_default=sa.func.now()),
         sa.Column("batch", sa.Integer), sa.Column("batch_start", sa.Date), sa.Column("event", sa.Text),
         sa.Column("version", sa.Text), sa.Column("champion_version", sa.Text),
         sa.Column("wape_candidate", sa.Float), sa.Column("wape_champion", sa.Float), sa.Column("detail", sa.Text))

sa.Table("batch_costs", meta,
         sa.Column("batch", sa.Integer, primary_key=True), sa.Column("policy", sa.Text, primary_key=True),
         sa.Column("batch_start", sa.Date), sa.Column("demand", sa.Float), sa.Column("sales", sa.Float),
         sa.Column("lost", sa.Float), sa.Column("holding", sa.Float), sa.Column("shortage", sa.Float),
         sa.Column("cost", sa.Float), sa.Column("fill_rate", sa.Float))

sa.Table("api_log", meta,
         sa.Column("id", sa.BigInteger().with_variant(sa.Integer, "sqlite"), primary_key=True, autoincrement=True),
         sa.Column("ts", sa.DateTime(timezone=True), server_default=sa.func.now()),
         sa.Column("endpoint", sa.Text), sa.Column("store", sa.Integer), sa.Column("product", sa.Integer),
         sa.Column("week", sa.Date), sa.Column("model_version", sa.Text), sa.Column("forecast", sa.Float),
         sa.Column("target_level", sa.Float), sa.Column("order_qty", sa.Float))

_engines: dict = {}


def engine(uri: str | None = None):
    uri = uri or MONITORING_DB_URI
    if uri not in _engines:
        _engines[uri] = sa.create_engine(uri)
        meta.create_all(_engines[uri], checkfirst=True)
    return _engines[uri]


def table(name: str) -> sa.Table:
    return meta.tables[name]


def delete_batch(batch: int, weeks: list, uri: str | None = None):
    """Idempotencia: repetir un lote borra antes lo que escribió la vez anterior."""
    with engine(uri).begin() as c:
        c.execute(table("predictions").delete().where(table("predictions").c.batch == batch))
        c.execute(table("batch_metrics").delete().where(table("batch_metrics").c.batch == batch))
        c.execute(table("model_events").delete().where(table("model_events").c.batch == batch))
        c.execute(table("batch_costs").delete().where(table("batch_costs").c.batch == batch))
        c.execute(table("actuals").delete().where(table("actuals").c.week.in_(weeks)))


def insert_df(name: str, df: pd.DataFrame, uri: str | None = None):
    if len(df):
        with engine(uri).begin() as c:
            c.execute(table(name).insert(), df.to_dict("records"))


def insert_row(name: str, row: dict, uri: str | None = None):
    with engine(uri).begin() as c:
        c.execute(table(name).insert(), [row])


def reset(uri: str | None = None):
    """Vacía las tablas de monitorización (para repetir la simulación desde el principio)."""
    with engine(uri).begin() as c:
        for name in ("predictions", "actuals", "batch_metrics", "model_events", "batch_costs"):
            c.execute(table(name).delete())


def read(sql: str, params: dict | None = None, uri: str | None = None) -> pd.DataFrame:
    with engine(uri).connect() as c:
        res = c.execute(sa.text(sql), params or {})
        return pd.DataFrame(res.fetchall(), columns=list(res.keys()))
