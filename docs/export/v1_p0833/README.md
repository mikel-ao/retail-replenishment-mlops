# Resultados publicados: versiones v1-v10, percentil 0,833

Copia de `docs/export/` (tablas `batch_costs`, `batch_metrics` y `model_events` de la base `monitoring`)
de la ejecución publicada de los 17 lotes, antes de pasar el percentil del nivel objetivo a
`config.QUANTILE_ALPHA = 0,65`. Son las cifras del README y de la memoria: 59.453 € el sistema, 62.003 €
el congelado y 57.870 € el benchmark.

- **Percentil**: 0,833 (`config.CRITICAL_RATIO`), como `quantile_alpha` del XGBoost cuantílico.
- **Ejecución**: 11-12-2026, de 11:43 a 12:56 UTC (`batch_metrics.created_at`), en Airflow.
- **Entorno**: v1 entrenada en el Mac con `scripts/train_initial.py` (entorno conda `retail-mlops`,
  xgboost 3.4.2); v2-v10, en el DAG `vn2_despliegue` dentro de la imagen de Airflow (Linux aarch64,
  xgboost 3.2.0, mlflow 3.18.1) en Docker Desktop del Mac.

No se modifica: el cuaderno 05 (`experiments/zoo/protocol.PUBLISHED_DIR`) comprueba al céntimo contra
esta copia, y los experimentos que repiten las versiones publicadas leen de aquí sus promociones.
