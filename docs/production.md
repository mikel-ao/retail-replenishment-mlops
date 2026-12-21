# Production system: details

Complement to the [README](../README.md#production-system).

## Model

Hybrid Prophet + XGBoost, after Elorza, Segura and Castellano (2026):

- **Prophet**, fitted per department group on aggregated demand, extracts trend and yearly seasonality. Its
  components enter XGBoost as features.
- **XGBoost (Tweedie)** forecasts the weekly mean demand of each series from lags, moving averages, the share of
  weeks without sales or without stock, and the product and store hierarchy.
- **Quantile XGBoost** forecasts the target level: the percentile `QUANTILE_ALPHA` = 0.65 of the demand of the
  next 3 weeks (`src/retail/config.py`). The value is logged as an MLflow parameter and in `meta.json`.
  Versions registered without it (the published ones, 0.833) only load with `kind="q_target_legacy"`; asking
  them for `kind="q_target"` raises an error instead of falling back to the mean.
- **Order** = max(0, target level − stock on hand − stock in transit).
- **No look-ahead.** All row features use data up to *t−3* (`tests/test_features.py`). VN2 allows *t−1*; lag 1
  is not leakage, but it does not improve the cost ([comparison](comparison.md#hybrid-decomposition-10-seeds-paired-by-seed-all-trained-on-linux)).

## Simulated production

Data from April 2021 to June 2024. The model is trained on data up to 26-12-2022 and the rest is replayed as
**16 batches of 4 weeks and one of 3** (67 order weeks, January 2023 – April 2024), one Airflow run per batch. Per batch:

1. **Ingestion.** Actual sales and the forecasts of the production model (`@champion`) and of a copy that is
   never retrained (`@frozen`, the reference) are stored.
2. **Monitoring.** WAPE, data drift with Evidently (Jensen-Shannon distance on 5 features) and simulated order
   costs.
3. **Decision.** Retrain if WAPE exceeds the reference by 10 % or if at least 30 % of the features drift. If the
   data-quality checks fail, an alert is raised and nothing is trained.
4. **Duel.** A challenger is trained without the last 2 weeks of the batch and compared with the champion on
   those 2 weeks. It is promoted only if it is at least 1 % better.
5. **Deployment.** The winner is retrained on the full batch, registered as `@champion`, and the API reloads it
   without restarting.

Alarms watch error and drift, not cost.

## Latest run (percentile 0.65)

All 17 batches in Airflow, everything trained inside the container (Linux aarch64, xgboost 3.2.0, MLflow
3.18.1). Exported with `scripts/export_results.py` to [`export/`](export/); the published run (0.833) is in
[`export/v1_p0833/`](export/v1_p0833/).

| Cost (€) | System (retrained) | Frozen model | VN2 benchmark (4 weeks) | Calibrated benchmark (3 weeks) |
|---|---:|---:|---:|---:|
| 17 batches | **52,409** | 54,642 | 57,870 | 51,823 |
| Batches 1–13 (2023) | 41,530 | 42,519 | 46,003 | 41,639 |
| Batches 14–17 (Jan–Apr 2024) | 10,879 | 12,123 | 11,868 | 10,184 |

- **System vs. frozen**: €2,233 less and better WAPE (0.562 vs. 0.580; better in 14 of 17 batches, the other 2
  use the same model). **8 promotions** (batches 2, 3, 4, 7, 8, 9, 12 and 15). The published run had 9: the
  batch-1 challenger is now less than 1 % better than the container-trained version 1.
- **vs. the published VN2 benchmark**: €5,461 cheaper, also in January–April 2024.
- **vs. the calibrated benchmark**: 1.1 % (€586) more for this run (seed 42); ~0.8 % (€404) for the mean of
  the 10 seeds of the comparison (€52,227 ± 198). Cheaper in 2023, more expensive in January–April 2024.
- The January 2024 overstock of the published run ([SHAP](explainability.md)) was mostly the percentile: cost
  in batches 14–17 goes from €14,659 to €10,879.
- The run equals seed 42 of the comparison to the cent. Compute time: about 15 minutes for the 17 batches on
  an Apple Silicon Mac with 8 GB.

## Reproducing the reported run

Train version 1 in the same environment as the retrainings (the Airflow container), not on the host:

```bash
docker compose up -d                       # without --build: keeps the image with xgboost 3.2.0
docker exec airflow mkdir -p /tmp/vn2/scripts
docker cp scripts/train_initial.py airflow:/tmp/vn2/scripts/train_initial.py
docker exec -e PYTHONPATH=/opt/airflow/project/src -e MPLCONFIGDIR=/tmp/mpl -w /tmp/vn2 \
    airflow python /tmp/vn2/scripts/train_initial.py
docker compose restart api
```

Then empty the monitoring tables inside the container (`retail.pipeline.reset()`), clear the `vn2_ingesta`
runs (`airflow tasks clear vn2_ingesta -s 2023-01-01 -e 2024-03-26 -y`) and unpause the DAG.

## CI/CD

GitHub Actions (`.github/workflows/pipeline.yml`) deploys the code; Airflow retrains and deploys the model.

- **CI**, on every push to `main` and every pull request, on GitHub runners: ruff, pytest and the image build.
  The tests check, among other things, that the cost simulator reproduces the official €4,334.0 of the VN2
  benchmark, that features do not use future data, that the API responds, that the registry refuses
  `kind="q_target"` on versions without `quantile_alpha`, and that the DAGs cover exactly the 17 batches.
- **CD**, only manual (`workflow_dispatch` on `main`; Actions → CI/CD → *Run workflow*): a self-hosted runner
  on the Mac pulls the code, rebuilds and restarts the containers and checks that every service responds. It
  ran on every push to `main` during the project; now that the data no longer change, it is manual, so the
  self-hosted runner is never exposed to pull requests on a public repository.

To use the CD on your machine: in GitHub, **Settings → Actions → Runners → New self-hosted runner**, follow the
instructions and start the runner with `./run.sh`. If the repository is not in
`~/repos/retail-replenishment-mlops`, create the Actions variable `DEPLOY_DIR` with its path.

## Repository layout

```
src/retail/        package with all the logic (data, features, models, monitoring, costs)
dags/              the 4 Airflow DAGs
api/               FastAPI service
frontend/          Streamlit app
scripts/           initial training, simulation without Airflow, export of results
notebooks/         EDA, baselines, model development, explainability (SHAP), model comparison
experiments/       model comparison (zoo/, runners, caches, figures); not mounted in production
grafana/           provisioned datasource and dashboard
postgres-init/     databases, users and monitoring tables
docker/            Dockerfiles
tests/             CI tests
data/raw/vn2/      VN2 data
vendor/vn2/        official VN2 scripts (validation of the cost simulator)
docs/              exports, figures, these notes and the course report (memoria/)
```

## Future work

- **Cost alarm**, in addition to error and drift: comparing each batch's cost with the benchmark's would have
  flagged the January 2024 over-ordering.
- **Choose the percentile inside the pipeline**, on the validation, at every retraining, instead of fixing it
  in the configuration.
- Already tested in the comparison, without improvement: features with sales up to *t−1* (lag 1) and a "weeks
  since peak" feature (+€1,056 with the full protocol).
- **Review the role of Prophet**: low weight, no gain on validation and late at the end of the season.
- **Finer drift**: with 5 monitored features, the drifting share moves in steps of 20 %.
- **Cloud deployment** of the API and the frontend.
