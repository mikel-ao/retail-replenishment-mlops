"""Crea el bucket de MLflow en MinIO y termina (servicio minio-init).

Espera a que MinIO responda (hasta 2 minutos) en lugar de fallar si aún está arrancando.
"""
import os
import sys
import time

import boto3

BUCKET = os.environ.get("MLFLOW_BUCKET", "mlflow")
s3 = boto3.client("s3", endpoint_url=os.environ.get("MINIO_URL", "http://minio:9000"))

for intento in range(60):
    try:
        buckets = [b["Name"] for b in s3.list_buckets()["Buckets"]]
        break
    except Exception as exc:
        print(f"MinIO aún no responde ({intento + 1}/60): {exc}", flush=True)
        time.sleep(2)
else:
    sys.exit("MinIO no ha respondido en 2 minutos")

if BUCKET in buckets:
    print(f"bucket {BUCKET} ya existe")
else:
    s3.create_bucket(Bucket=BUCKET)
    print(f"bucket {BUCKET} creado")
