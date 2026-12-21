# Misma versión de Python que el entorno retail-mlops (3.11), que es quien registra el champion inicial
FROM apache/airflow:3.4.0-python3.11

# Lo que necesitan las tareas. Se repite apache-airflow==3.4.0 para que pip no lo cambie.
# mlflow, la misma versión que el entorno retail-mlops. xgboost fijado en 3.2.0: es la versión de la imagen
# con la que se entrenaron v2-v10 y todas las ejecuciones del híbrido de la comparativa (cuaderno 05; los
# árboles cambian con la versión y la plataforma, §3). El Mac tiene otra (3.4.2): no son intercambiables.
# evidently 0.7 no funciona con pandas 3: pandas<3. Airflow no depende de pandas, así que no le afecta.
RUN pip install --no-cache-dir \
    "apache-airflow==3.4.0" \
    "pandas<3" numpy scipy requests python-dateutil \
    "xgboost==3.2.0" scikit-learn prophet \
    "mlflow==3.18.1" "evidently==0.7.23"
