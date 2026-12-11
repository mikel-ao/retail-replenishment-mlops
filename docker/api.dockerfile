# Misma versión de Python que el entorno retail-mlops y la imagen de Airflow: el modelo se carga con cloudpickle.
FROM python:3.11-slim

# Mismas librerías que el entrenamiento (pandas<3, xgboost, mlflow 3.18.1). La API no entrena con Prophet (los
# componentes van dentro del modelo), pero los modelos registrados antes de hacer lazy su import cargan el código
# de retail que importa prophet al principio: se instala para poder servir cualquier versión del registro.
RUN pip install --no-cache-dir \
    "pandas<3" numpy scikit-learn "xgboost>=3.0" python-dateutil prophet \
    "mlflow==3.18.1" sqlalchemy psycopg2-binary \
    "fastapi>=0.110" "uvicorn[standard]"

WORKDIR /app
EXPOSE 9696
CMD ["uvicorn", "main:app", "--app-dir", "/app/api", "--host", "0.0.0.0", "--port", "9696", "--workers", "1"]
