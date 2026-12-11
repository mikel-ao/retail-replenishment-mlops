"""DAG 4 · Despliegue: reentrena el challenger ganador con el lote completo, lo registra en MLflow como
@champion y avisa a la API para que lo cargue (cuando la API esté en el stack)."""
import os
from datetime import datetime, timedelta

from airflow.sdk import Param, dag, task

from _common import LOTE_PARAM, pipeline


@dag(
    dag_id="vn2_despliegue",
    schedule=None,                     # lo lanza el entrenamiento
    start_date=datetime(2023, 1, 2),
    catchup=False,
    is_paused_upon_creation=False,
    params={"batch": Param(None, **LOTE_PARAM),
            "promote": Param(False, type="boolean"),
            "wape_challenger": Param(None, type=["null", "number"]),
            "wape_champion": Param(None, type=["null", "number"]),
            "champion_version": Param(None, type=["null", "string"]),
            "trigger": Param("manual", type="string")},
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},   # fallos de red con MLflow
    tags=["vn2", "despliegue"],
)
def vn2_despliegue():

    @task
    def promover(**context) -> str:
        r = dict(context["params"])
        if not r.get("batch") or r.get("wape_challenger") is None:
            raise ValueError("Este DAG lo lanza vn2_entrenamiento con el resultado del duelo")
        return pipeline().promote(int(r["batch"]), r)

    @task
    def recargar_api(version: str) -> None:
        url = os.environ.get("API_URL")
        if not url:
            print(f"v{version} es @champion. La API aún no está en el stack: no hay nada que recargar.")
            return
        import requests
        try:
            resp = requests.post(f"{url}/reload", timeout=120)
        except requests.ConnectionError as exc:
            # La API no está levantada: no es un fallo del despliegue. El modelo ya es @champion en MLflow
            # y la API lo cargará al arrancar. Se avisa en el log en lugar de tumbar toda la cadena.
            print(f"AVISO: la API no responde en {url} ({exc.__class__.__name__}). "
                  f"v{version} ya es @champion; la API lo cargará al arrancar.")
            return
        resp.raise_for_status()   # si la API responde con error, sí es un fallo: no ha podido cargar el modelo
        print(resp.json())

    recargar_api(promover())


vn2_despliegue()
