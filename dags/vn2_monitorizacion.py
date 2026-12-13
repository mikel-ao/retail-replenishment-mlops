"""DAG 2 · Monitorización: calidad del dato, WAPE, data drift (Evidently), coste en € de la política de
pedidos (sistema, congelado y benchmark) y decisión.
Si hay que reentrenar, lanza el entrenamiento y espera a que termine."""
from datetime import datetime, timedelta

from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, task

from _common import LOTE_PARAM, batch_number, pipeline


@dag(
    dag_id="vn2_monitorizacion",
    schedule=None,                     # la lanza la ingesta
    start_date=datetime(2023, 1, 2),
    catchup=False,
    is_paused_upon_creation=False,     # si estuviera pausado, la cadena se quedaría parada
    render_template_as_native_obj=True,
    params={"lote": Param(None, **LOTE_PARAM)},
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},   # fallos de red con MLflow
    tags=["vn2", "monitorizacion"],
)
def vn2_monitorizacion():

    @task
    def lote(**context) -> dict:
        return {"lote": batch_number(context)}

    @task
    def calcular_metricas(p: dict) -> dict:
        m = pipeline().monitor_batch(p["lote"])
        return {"lote": p["lote"], "decision": m["decision"]}

    @task
    def calcular_costes(m: dict) -> dict:
        return pipeline().costs_batch(m["lote"])

    @task.branch
    def decidir(m: dict) -> str:
        print(f"Decisión: {m['decision']}")
        return "lanzar_entrenamiento" if m["decision"].startswith("retrain") else "sin_reentrenar"

    metricas = calcular_metricas(lote())
    costes = calcular_costes(metricas)
    rama = decidir(metricas)
    costes >> rama

    entrenar = TriggerDagRunOperator(
        task_id="lanzar_entrenamiento",
        trigger_dag_id="vn2_entrenamiento",
        conf="{{ ti.xcom_pull(task_ids='calcular_metricas') }}",
        wait_for_completion=True,
        deferrable=True,                                   # espera sin ocupar un hueco de ejecución
        retries=0,                                         # los reintentos los hace el DAG lanzado, no este
        poke_interval=10,
        allowed_states=["success"],
        failed_states=["failed"],
    )
    rama >> [entrenar, EmptyOperator(task_id="sin_reentrenar")]


vn2_monitorizacion()
