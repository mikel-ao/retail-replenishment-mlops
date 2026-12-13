"""DAG 3 · Entrenamiento: entrena el challenger sin las 2 últimas semanas del lote y lo enfrenta al
champion en esas 2 semanas. Si gana, lanza el despliegue y espera a que termine."""
from datetime import datetime, timedelta

from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, task

from _common import LOTE_PARAM, batch_number, pipeline


@dag(
    dag_id="vn2_entrenamiento",
    schedule=None,                     # la lanza la monitorización
    start_date=datetime(2023, 1, 2),
    catchup=False,
    is_paused_upon_creation=False,
    render_template_as_native_obj=True,
    params={"lote": Param(None, **LOTE_PARAM),
            "decision": Param("manual", type="string")},
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},   # fallos de red con MLflow
    tags=["vn2", "entrenamiento"],
)
def vn2_entrenamiento():

    @task
    def duelo(**context) -> dict:
        return pipeline().duel(batch_number(context), context["params"].get("decision", "manual"))

    @task.branch
    def decidir(r: dict) -> str:
        return "lanzar_despliegue" if r["promote"] else "challenger_rechazado"

    resultado = duelo()
    rama = decidir(resultado)

    desplegar = TriggerDagRunOperator(
        task_id="lanzar_despliegue",
        trigger_dag_id="vn2_despliegue",
        conf="{{ ti.xcom_pull(task_ids='duelo') }}",
        wait_for_completion=True,
        deferrable=True,                                   # espera sin ocupar un hueco de ejecución
        retries=0,                                         # los reintentos los hace el DAG lanzado, no este
        poke_interval=10,
        allowed_states=["success"],
        failed_states=["failed"],
    )
    rama >> [desplegar, EmptyOperator(task_id="challenger_rechazado")]


vn2_entrenamiento()
