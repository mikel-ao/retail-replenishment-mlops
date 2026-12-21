"""Exporta las tablas de resultados de la monitorización (Postgres) a docs/export/, en el formato de COPY de
Postgres (el de los CSV publicados): batch_costs, batch_metrics y model_events.

Uso, con el stack levantado:
    python scripts/export_results.py                 (base monitoring en localhost:5432, el valor por defecto)
    python scripts/export_results.py --dest otra/carpeta

Los resultados publicados con el percentil 0,833 están archivados en docs/export/v1_p0833/ y no se tocan.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail import db  # noqa: E402

QUERIES = {
    "batch_costs": "SELECT * FROM batch_costs ORDER BY batch, "
                   "CASE policy WHEN 'sistema' THEN 0 WHEN 'congelado' THEN 1 WHEN 'benchmark' THEN 2 ELSE 3 END",
    "batch_metrics": "SELECT * FROM batch_metrics ORDER BY batch",
    "model_events": "SELECT * FROM model_events ORDER BY id",
}
PROTECTED = ROOT / "docs" / "export" / "v1_p0833"


def export(dest: Path, uri: str | None = None) -> dict[str, int]:
    dest = dest.resolve()
    if dest == PROTECTED.resolve():
        raise SystemExit(f"{dest} es el archivo de los resultados publicados: no se sobrescribe")
    dest.mkdir(parents=True, exist_ok=True)
    n = {}
    raw = db.engine(uri).raw_connection()
    try:
        cur = raw.cursor()
        for name, sql in QUERIES.items():
            with open(dest / f"{name}.csv", "w") as f:
                cur.copy_expert(f"COPY ({sql}) TO STDOUT WITH CSV HEADER", f)
            n[name] = sum(1 for _ in open(dest / f"{name}.csv")) - 1
    finally:
        raw.close()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=ROOT / "docs" / "export")
    a = ap.parse_args()
    for name, rows in export(a.dest).items():
        print(f"{a.dest / name}.csv: {rows} filas")


if __name__ == "__main__":
    main()
