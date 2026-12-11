"""Los DAGs se cargan sin errores y la ingesta recorre exactamente los 17 lotes."""
import pytest

airflow = pytest.importorskip("airflow")


def test_dags_load():
    from pathlib import Path

    from airflow.models.dagbag import DagBag
    bag = DagBag(dag_folder=str(Path(__file__).resolve().parents[1] / "dags"))
    assert not bag.import_errors
    assert {"vn2_ingesta", "vn2_monitorizacion", "vn2_entrenamiento", "vn2_despliegue"} <= set(bag.dags)

    from airflow.timetables.base import TimeRestriction
    d = bag.dags["vn2_ingesta"]
    restr = TimeRestriction(earliest=d.start_date, latest=d.end_date, catchup=True)
    dates, nxt = [], d.timetable.next_dagrun_info(last_automated_data_interval=None, restriction=restr)
    while nxt and len(dates) < 30:
        dates.append(nxt.logical_date.date().isoformat())
        nxt = d.timetable.next_dagrun_info(last_automated_data_interval=nxt.data_interval, restriction=restr)
    assert len(dates) == 17 and dates[0] == "2023-01-02" and dates[-1] == "2024-03-25"
