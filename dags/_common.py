"""Utilidades compartidas por los DAGs (Airflow no lo carga como DAG: no define ninguno)."""
import os
import sys

PROJECT_SRC = os.path.join(os.environ.get("PROJECT_DIR", "/opt/airflow/project"), "src")


def pipeline():
    """Importa el paquete retail DENTRO de la tarea, no al leer el DAG (el scheduler no carga pandas ni XGBoost)."""
    if PROJECT_SRC not in sys.path:
        sys.path.insert(0, PROJECT_SRC)
    from retail import pipeline as p
    return p


def batch_number(context) -> int:
    """Número de lote: del parámetro `lote` (lanzado a mano o por otro DAG) o de la fecha lógica."""
    n = context["params"].get("lote")
    if n:
        return int(n)
    date = context.get("logical_date")
    if date is None:
        raise ValueError("Lanzado a mano sin parámetros: indica el lote (1-17)")
    return pipeline().batch_for_date(date).number


LOTE_PARAM = {"type": ["null", "integer"], "minimum": 1, "maximum": 17}
