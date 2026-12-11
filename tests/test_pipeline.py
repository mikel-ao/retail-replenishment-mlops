"""Lotes, reglas de decisión y métricas."""
import numpy as np
import pandas as pd

from retail import monitor
from retail.metrics import wape
from retail.pipeline import batch_for_date, batches


def test_17_batches():
    b = batches()
    assert len(b) == 17
    assert b[0].start == pd.Timestamp("2023-01-02") and b[-1].end == pd.Timestamp("2024-04-08")
    assert all(len(x.weeks) == 4 for x in b[:-1]) and len(b[-1].weeks) == 3
    assert batch_for_date("2023-01-30").number == 2


def test_decision_rules():
    assert monitor.decide(False, 2.0, 1.0) == "quality_alert"        # la calidad es una puerta
    assert monitor.decide(True, 1.2, 0.0) == "retrain_performance"
    assert monitor.decide(True, 1.0, 0.4) == "retrain_drift"
    assert monitor.decide(True, 1.0, 0.2) == "ok"


def test_wape_ignores_unknown_demand():
    y = np.array([10, np.nan, 0, 5.0])
    assert wape(y, np.array([8, 100, 1, 5.0])) == (2 + 1) / 15
