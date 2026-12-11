"""Recorre los lotes de producción sin Airflow (para depurar la lógica antes de los DAGs).

Uso, con el stack levantado:
    python scripts/simulate.py --reset            todos los lotes desde cero
    python scripts/simulate.py --from 5 --to 7    solo unos lotes
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5001")

from retail import db, pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="first", type=int, default=1)
    ap.add_argument("--to", dest="last", type=int, default=len(pipeline.batches()))
    ap.add_argument("--reset", action="store_true", help="vacía la monitorización y vuelve al champion inicial")
    a = ap.parse_args()
    if a.reset:
        pipeline.reset()
        print("Monitorización vaciada y @champion = @frozen")
    t0 = time.time()
    for n in range(a.first, a.last + 1):
        pipeline.run_batch(n)
    print(f"\n{a.last - a.first + 1} lotes en {time.time() - t0:.0f} s")
    print(db.read("SELECT batch, batch_start, round(CAST(wape AS numeric), 3) AS wape, "
                  "round(CAST(wape_frozen AS numeric), 3) AS wape_frozen, model_version, decision "
                  "FROM batch_metrics ORDER BY batch").to_string(index=False))
    print(db.read("SELECT batch, event, version, champion_version, detail FROM model_events ORDER BY batch")
          .to_string(index=False))


if __name__ == "__main__":
    main()
