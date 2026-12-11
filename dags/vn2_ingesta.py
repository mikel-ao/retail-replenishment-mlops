"""DAG 1 · Ingesta: cada 4 semanas llega un lote (2023-01-02 → 2024-03-25, 17 lotes), se guardan las
ventas reales y las previsiones del champion y del congelado, y se lanza la monitorización.
Es el único DAG con horario: al activarlo recorre los 17 lotes (catchup) de uno en uno."""
from datetime import datetime, timedelta

from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, task
from airflow.timetables.trigger import DeltaTriggerTimetable

from _common import LOTE_PARAM, batch_number, pipeline


@dag(
    dag_id="vn2_ingesta",
    schedule=DeltaTriggerTimetable(timedelta(weeks=4)),   # lotes de 4 semanas, no meses naturales
    start_date=datetime(2023, 1, 2),
    end_date=datetime(2024, 3, 25),                        # inicio del lote 17
    catchup=True,
    max_active_runs=1,                                     # un lote no empieza hasta que acaba el anterior
    render_template_as_native_obj=True,
    params={"lote": Param(None, **LOTE_PARAM)},
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},   # fallos de red con MLflow
    tags=["vn2", "ingesta"],
)
def vn2_ingesta():

    @task
    def lote(**context) -> dict:
        return {"lote": batch_number(context)}

    @task
    def recibir_lote(p: dict) -> dict:
        return pipeline().ingest(p["lote"])

    @task
    def previsiones(p: dict, _recibido: dict) -> dict:
        return pipeline().predict(p["lote"])

    p = lote()
    prev = previsiones(p, recibir_lote(p))

    monitorizar = TriggerDagRunOperator(
        task_id="lanzar_monitorizacion",
        trigger_dag_id="vn2_monitorizacion",
        conf="{{ ti.xcom_pull(task_ids='lote') }}",
        wait_for_completion=True,                          # el lote no termina hasta que termina la cadena
        deferrable=True,                                   # espera sin ocupar un hueco de ejecución
        retries=0,                                         # los reintentos los hace el DAG lanzado, no este
        poke_interval=10,
        allowed_states=["success"],
        failed_states=["failed"],
    )
    prev >> monitorizar


vn2_ingesta()
