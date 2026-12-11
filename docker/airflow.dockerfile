# Misma versión de Python que el entorno retail-mlops (3.11), que es quien registra el champion inicial
FROM apache/airflow:3.4.0-python3.11

# Lo que necesitan las tareas. Se repite apache-airflow==3.4.0 para que pip no lo cambie.
# Mismas versiones de mlflow y xgboost que el entorno retail-mlops, que es quien registra el champion inicial.
# evidently 0.7 no funciona con pandas 3: pandas<3. Airflow no depende de pandas, así que no le afecta.
RUN pip install --no-cache-dir \
    "apache-airflow==3.4.0" \
    "pandas<3" numpy scipy requests python-dateutil \
    "xgboost>=3.0" scikit-learn prophet \
    "mlflow==3.18.1" "evidently==0.7.23"
