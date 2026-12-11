FROM python:3.11-slim

# psycopg2: backend en PostgreSQL · boto3: artefactos en MinIO (S3)
RUN pip install --no-cache-dir mlflow==3.18.1 psycopg2-binary==2.9.13 boto3

EXPOSE 5000

# --artifacts-destination: el servidor sube y baja los modelos a MinIO; los clientes
#   (tu Mac, Airflow, la API) solo necesitan MLFLOW_TRACKING_URI, sin credenciales de MinIO.
# --allowed-hosts: MLflow 3 rechaza (403) hosts que no sean localhost; "mlflow" es el
#   nombre del servicio con el que llegarán Airflow y la API.
CMD ["sh", "-c", "mlflow server \
  --backend-store-uri ${MLFLOW_BACKEND_URI} \
  --artifacts-destination ${MLFLOW_ARTIFACTS_DESTINATION} \
  --host 0.0.0.0 --port 5000 \
  --allowed-hosts 'mlflow:*,localhost:*,127.0.0.1:*'"]
