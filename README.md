# Retrained tabular ML vs. time-series foundation models for weekly stock replenishment (VN2)

A comparison, measured in euros, of a tabular ML model retrained per batch (Prophet + XGBoost) against
pretrained time-series foundation models (Chronos-2 from Amazon, TimesFM from Google, TiRex from NXAI and Kumo
from NVIDIA), with classical statistical methods and the VN2 benchmark rule as references, inside a complete
MLOps system for weekly replenishment (599 series).

> Notebooks, code comments and the course report (docs/memoria) are in Spanish.

---

## Key results

**Question: retrained tabular ML or time-series foundation models?** Same simulator, same information at
order time and the same 16 batches of 4 weeks and one of 3 (67 order weeks, January 2023 – April 2024):

- **The target percentile weighs more than the gap between models.** Choosing the target percentile on the 2022 validation
  (0.65 instead of the single-period critical ratio 0.833) saves about **€8,600** on the tabular model. For
  every model, the single-period critical ratio costs more than the gap between that model and the best model
  at validated percentiles.
- **With the calibrated policy, tabular ML beats the foundation models**: €52,227 ± 198 (mean ± s.d. over 10
  seeds) against €57,761–61,271 for the zero-shot models (**€5,500–9,000** more) and €65,618–67,212 for Kumo.
- **The calibrated rule beats both.** The VN2 benchmark with its weeks of cover chosen on the same validation
  costs €51,823: **~0.8 % less** than tabular ML (mean of 10 seeds; 1.1 % less than the production run, seed
  42); the foundation models cost 11.5–29.7 % more.
- **The best WAPE does not give the lowest cost.** The zero-shot foundation models have the best mean forecast
  (WAPE 0.544–0.548 vs. 0.563), but cost more: the cost depends on the 3-week quantile, not on the accuracy of the mean forecast.
- **Production goes from €59,453 to €52,409** with the validated percentile and all models trained in one
  environment.

![The ordering policy weighs more than the model](docs/img/comparativa/b_politica_frente_a_modelo.png)

---

## The problem

Data: the VN2 Inventory Planning Challenge (Vandeput, 2026), weekly sales of 599 store × product series with
anonymized products and stores, from April 2021 to June 2024.

- **Costs**: €1 per unit of lost sales (shortage) and €0.20 per unit and week of stock left on hand at the end
  of the week (holding).
- **Timing**: the order for week *k* is placed before week *k*, with sales known up to week *k−1*, and arrives
  at the start of week *k+2* (2 weeks of lead time). The next order arrives in *k+3*, so stock on hand plus
  stock in transit must cover the demand of weeks *k*, *k+1* and *k+2*.
- **Policy (order-up-to)**: order = max(0, *S_k* − on hand − in transit), where the target level *S_k* is a
  percentile of the demand of the next 3 weeks.
- **Censored demand**: in weeks without stock, sales are not demand. Those weeks are excluded from targets and
  metrics instead of being treated as zero demand.

The cost simulator (`src/retail/policy.py`) reproduces the official VN2 result of the benchmark orders
(€4,334.0, `tests/test_policy.py`).

---

## What was compared

| Type | Model | Origin | Architecture |
|---|---|---|---|
| Rule | VN2 benchmark: 13-week moving average × seasonal factor, 4 weeks of cover | SupChains (VN2) | moving average × seasonal factor |
| Classical | Croston SBA | Syntetos & Boylan (2005) | exponential smoothing (intermittent demand) |
| Classical | TSB | Teunter et al. (2011) | exponential smoothing (intermittent demand) |
| Classical | AutoETS | Hyndman et al. (2002) | exponential smoothing (state space) |
| Classical | Seasonal naive (52 weeks) | — | seasonal naive |
| Tabular ML | Hybrid Prophet + XGBoost, retrained per batch or frozen | this work, after Elorza et al. (2026) | gradient-boosted trees (XGBoost) + Prophet |
| Time-series foundation model, zero-shot | Chronos-2 (with and without covariates) | Amazon | transformer (encoder) |
| Time-series foundation model, zero-shot | TimesFM 2.5 | Google | transformer (decoder) |
| Time-series foundation model, zero-shot | TiRex | NXAI | xLSTM |
| Time-series foundation model, trained head | Kumo Forecast (fixed head or retrained per batch) | NVIDIA | transformer (frozen MOMENT encoder) + head |

The classical models are run with statsforecast. **Protocol** (code in `experiments/zoo/`):

1. **Information up to *t−1***: for every model, the inventory position (on hand and in transit) uses the
   sales known up to the previous week (the VN2 rule), and the forecast covers weeks *t*, *t+1* and *t+2*.
   The time-series models receive their context up to *t−1*; the hybrid's features use lag 3 (data up to
   *t−3*; lag 1 was tested without improvement).
2. **Censored demand as NaN**: stock-out weeks enter the context as missing values (or masked), not as zeros.
   statsforecast does not accept gaps, so for the classical models they are imputed with the mean of the
   previous 8 in-stock weeks.
3. **Percentile chosen only on the 2022 validation** (12 order weeks, 10 Oct – 26 Dec 2022) and fixed before
   looking at the 17 batches. The benchmark gets the same opportunity: it chooses its weeks of cover (3
   instead of 4: the "calibrated benchmark").
4. **10 seeds for the models with randomness** (the hybrid), all trained in the same environment (the Airflow
   image). The other models are deterministic.
5. **The same simulator for all**, checked to the cent against the published costs. Each hybrid variant
   repeats the production rules of `pipeline.py` (monitoring, retraining, duels and promotions).

Details (percentile aggregation, covariates, validation curves, extra variants): [docs/comparison.md](docs/comparison.md).

---

## Results

Paper: [*Policy before model: a cost-based comparison of retrained gradient-boosted trees and time-series
foundation models for weekly replenishment*](docs/paper/paper.pdf) (tag `paper-v1`).

Cost over the 17 batches (€). Seeded models: mean ± s.d. over 10 seeds. Full table, also with percentile
0.833 for every model: [`docs/export/comparativa_modelos.csv`](docs/export/comparativa_modelos.csv).

| Model | Type | Percentile | Cost, 17 batches | Batches 1–13 (2023) | Batches 14–17 (Jan–Apr 2024) | WAPE |
|---|---|---|---:|---:|---:|---:|
| VN2 benchmark, 3 weeks of cover (calibrated) | rule | — | 51,823 | 41,639 | 10,184 | 0.584 |
| Hybrid, retrained per batch, lag 3 | tabular ML | 0.65 | 52,227 ± 198 | 41,362 | 10,865 | 0.563 |
| Hybrid, retrained per batch, lag 1 | tabular ML | 0.65 | 52,543 ± 381 | 41,621 | 10,922 | 0.551 |
| VN2 benchmark + percentile | rule | 0.55 | 53,527 | 42,752 | 10,775 | 0.584 |
| Hybrid, no retraining, lag 3 | tabular ML | 0.65 | 54,142 ± 358 | 42,218 | 11,923 | 0.575 |
| Chronos-2 + covariates | foundation, zero-shot | 0.70 | 57,761 | 43,709 | 14,052 | 0.544 |
| VN2 benchmark, 4 weeks of cover (published) | rule | — | 57,870 | 46,003 | 11,868 | 0.584 |
| Hybrid, retrained per batch (published run) | tabular ML | 0.833 | 59,453 | 44,794 | 14,659 | 0.560 |
| Chronos-2 | foundation, zero-shot | 0.70 | 60,158 | 46,698 | 13,460 | 0.548 |
| TimesFM 2.5 | foundation, zero-shot | 0.75 | 61,251 | 48,066 | 13,185 | 0.546 |
| TiRex | foundation, zero-shot | 0.70 | 61,271 | 47,217 | 14,054 | 0.548 |
| Croston SBA | classical | 0.70 | 62,648 | 47,638 | 15,009 | 0.600 |
| Seasonal naive | classical | 0.60 | 63,775 | 49,542 | 14,233 | 0.742 |
| TSB | classical | 0.70 | 64,008 | 48,319 | 15,689 | 0.610 |
| Kumo, fixed head | foundation, trained head | 0.75 | 65,618 | 50,379 | 15,239 | 0.624 |
| Kumo, head retrained per batch | foundation, trained head | 0.75 | 67,212 | 49,978 | 17,234 | 0.610 |
| AutoETS | classical | 0.70 | 72,279 | 52,857 | 19,422 | 0.610 |

![Cost with the percentile chosen on 2022 validation](docs/img/comparativa/a_coste_por_modelo.png)

![Forecast accuracy does not decide the cost](docs/img/comparativa/c_wape_frente_a_coste.png)

- The hybrid does not beat the calibrated benchmark with any of the 10 seeds (best seed: €51,874). It is
  cheaper in 2023 (batches 1–13) and more expensive in January–April 2024 (batches 14–17).
- **Kumo** is behind every other model except AutoETS. Its head was undertrained (3 epochs
  fixed a priori, with the training loss still falling 5–8 % in the last one), so the result holds for this
  configuration, not for Kumo in general.

Analysis: [notebook 05](notebooks/05_comparativa_modelos.ipynb). Figures (a)–(f), in PDF and PNG, are in
`docs/img/comparativa/` and are generated with `python experiments/figuras_comparativa.py`.

---

## Production system

The hybrid runs in a complete MLOps loop. GitHub Actions tests **the code** on every push and deploys it on manual
trigger; Airflow retrains and deploys **the model**.

```mermaid
flowchart LR
    subgraph Airflow["Airflow (orchestration)"]
        I[vn2_ingesta] --> M[vn2_monitorizacion]
        M -- "drift or high error" --> E[vn2_entrenamiento]
        E -- "challenger wins" --> D[vn2_despliegue]
    end
    D -- "@champion" --> MLF[(MLflow<br/>model registry)]
    MLF --- S3[(MinIO<br/>artifacts)]
    I & M --> PG[(Postgres<br/>monitoring)]
    D -- "/reload" --> API[FastAPI]
    MLF --> API
    API --> FE[Streamlit]
    PG --> G[Grafana]
```

| Component | Tool | Local port |
|---|---|---|
| Orchestration | Airflow 3.4 | [8080](http://localhost:8080) |
| Model registry and tracking | MLflow 3.18 | [5001](http://localhost:5001) |
| Data lake (artifacts) | MinIO | [9001](http://localhost:9001) |
| Data warehouse (monitoring) | Postgres 17 | 5432 |
| Model serving | FastAPI | [9696/docs](http://localhost:9696/docs) |
| Monitoring | Grafana + Evidently | [3000](http://localhost:3000) |
| Frontend | Streamlit | [8501](http://localhost:8501) |
| CI/CD | GitHub Actions | — |

Everything runs with Docker Compose on an 8 GB laptop (Docker Desktop with 6 GB).

- **Model**: Prophet, fitted per department group on aggregated demand, gives trend and yearly seasonality as
  features; XGBoost (Tweedie) forecasts the weekly mean of each series; a quantile XGBoost forecasts the target
  level, the **0.65 percentile** of 3-week demand (`QUANTILE_ALPHA` in `src/retail/config.py`). Row features
  use data up to *t−3* (`tests/test_features.py`).
- **Simulated production**: the model is trained on data up to 26-12-2022; the rest arrives as 16 batches of
  4 weeks and one of 3 (67 order weeks), one Airflow run each (`vn2_ingesta`, catchup).
- **Monitoring** per batch: WAPE of `@champion` and of a never-retrained copy (`@frozen`), Evidently drift
  (Jensen-Shannon distance on 5 features), data-quality checks and simulated order costs, in Postgres and
  Grafana. Retraining is triggered if WAPE exceeds the reference by 10 % or if at least 30 % of the features
  drift.
- **Challenger/champion duel**: the challenger is trained without the last 2 weeks of the batch and both are
  compared on those weeks; it is promoted only if it is at least 1 % better, then retrained on the full batch,
  registered as `@champion` and reloaded by the API.
- **CI/CD** (`.github/workflows/pipeline.yml`): CI (ruff, pytest, image build) on every push to `main` and
  every pull request, on GitHub runners. CD (update, rebuild and smoke test on a self-hosted runner) **only
  manual** (`workflow_dispatch` on `main`).

Latest run (percentile 0.65, everything trained inside the Airflow container): €52,409, against €54,642 for
the frozen model, €57,870 for the published VN2 benchmark and €51,823 for the calibrated one; 8 promotions.

More: [docs/production.md](docs/production.md) (run results, monitoring, CI/CD set-up, repository layout,
future work) and [docs/explainability.md](docs/explainability.md) (SHAP).

![Grafana dashboard](docs/img/grafana_dashboard.png)

---

## How the project evolved

1. It started as the MLOps project of a Data Engineering course, built around the hybrid Prophet + XGBoost
   model with the critical ratio 1 / (1 + 0.2) ≈ 0.833 as target percentile.
2. The model comparison (notebook 05) was added afterwards.
3. The comparison exposed an error in the policy: a single-period critical ratio applied to a 3-week target,
   while a surplus unit stays on the shelf about 2 weeks. Choosing the percentile on the 2022 validation
   (0.65) saves about €8,600; production now uses it (`QUANTILE_ALPHA`).
4. The published run mixed environments: version 1 was trained on the Mac (xgboost 3.4.2) and later versions
   in the Airflow container (Linux, xgboost 3.2.0). With the same code, data and seed, the platform moved the
   cost by thousands of euros (€56,975 all on the Mac vs. €60,076 all on Linux, at 0.833, both with the
   published promotion schedule). The €60,703 implied by the cascade in figure (f) is also all on Linux, but
   with the promotions that its own monitoring and duels decide, so it adds that effect. Training now runs
   only in the container, with xgboost pinned to 3.2.0 in `docker/airflow.dockerfile`.
5. Using sales up to *t−1* (lag 1) is legitimate under the VN2 rules, but does not improve the cost (+€316 ±
   455 at the validated percentile, within seed noise).
6. The published results (percentile 0.833, €59,453, 9 promotions) are archived in
   [`docs/export/v1_p0833/`](docs/export/v1_p0833/).

---

## How to run

**Requirements:** Docker Desktop (at least 6 GB of RAM) and conda.

```bash
git clone https://github.com/mikel-ao/retail-replenishment-mlops.git
cd retail-replenishment-mlops
cp .env.example .env
conda env create -f environment.yml
conda activate retail-mlops
```

The passwords in `.env.example`, `postgres-init/` and Grafana are for local development only: change them if
you expose any service outside your machine.

**1. Start the stack**

```bash
docker compose up -d --build
```

**2. Train and register the initial model**

```bash
python scripts/train_initial.py
```

It registers a version in MLflow with the aliases `@champion` and `@frozen`. Then restart the API so that it
loads it:

```bash
docker compose restart api
```

To reproduce the reported numbers, train inside the Airflow container instead, the same environment as the
retrainings ([docs/production.md](docs/production.md#reproducing-the-reported-run)).

**3. Reproduce production**

In Airflow ([localhost:8080](http://localhost:8080)), enable `vn2_monitorizacion`, `vn2_entrenamiento` and
`vn2_despliegue` first, and `vn2_ingesta` last. Once enabled, it runs the 17 batches one by one (catchup).

Alternative without Airflow, for debugging (runs on the host, a different environment):

```bash
python scripts/simulate.py --reset
```

**4. Results**

- Grafana: [localhost:3000](http://localhost:3000) (user `admin`, password `GRAFANA_ADMIN_PASSWORD` from `.env`).
- Frontend: [localhost:8501](http://localhost:8501).
- API: [localhost:9696/docs](http://localhost:9696/docs).
- Monitoring tables to CSV: `python scripts/export_results.py` (writes to `docs/export/`).

**5. Model comparison** (from the caches, without retraining)

The caches that notebook 05 and the figures read (forecasts and runs of every model; Kumo's are already in
the repository) are in `vn2-paper-v1-cache.tar.gz` (95 MB), attached to the GitHub release
[`paper-v1`](https://github.com/mikel-ao/retail-replenishment-mlops/releases/tag/paper-v1). The first command
downloads it, checks its SHA256 sum and unpacks it into `experiments/cache/`:

```bash
python experiments/descargar_caches.py
python experiments/run_notebook.py experiments/nb05_comparativa.py notebooks/05_comparativa_modelos.ipynb
python experiments/figuras_comparativa.py
```

---

## Course report (Spanish)

[`docs/memoria/`](docs/memoria/) ([PDF](docs/memoria/memoria.pdf)). It describes the version with percentile
0.833; the current results are those in this README.

---

## License

Code under the [MIT](LICENSE) license. VN2 data under [CC BY 4.0](vendor/vn2/LICENSE-DATA).

---

## References

- Vandeput, N. (2026). *VN2 Inventory Planning Challenge* (v1.0.1). SupChains. Zenodo.
  https://doi.org/10.5281/zenodo.23265416 (CC BY 4.0).
- Elorza, M., Segura, S. and Castellano, E. (2026). Reducing product waste within the retail industry: a
  post-COVID-19 era study on enhancing demand prediction with hybrid prediction models. *Applied Economics*,
  58(2), 332–347. https://doi.org/10.1080/00036846.2025.2452538
- Elorza, M., Segura, S. and Castellano, E. (2025). Prediction of customer demand for perishable products in
  retail inventory management, using the hybrid Prophet-XGBoost model during the post-COVID-19 period.
  *Applied Economics Letters*, 32(17), 2453–2459. https://doi.org/10.1080/13504851.2024.2333995
- Taylor, S. J. & Letham, B. (2018). Forecasting at Scale. *The American Statistician*, 72(1), 37–45.
  doi:10.1080/00031305.2017.1380080
- Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*, 785–794.
  doi:10.1145/2939672.2939785
- Croston, J. D. (1972). Forecasting and Stock Control for Intermittent Demands. *Operational Research
  Quarterly*, 23(3), 289–303.
- Syntetos, A. A. & Boylan, J. E. (2005). The accuracy of intermittent demand estimates. *International
  Journal of Forecasting*, 21(2), 303–314. doi:10.1016/j.ijforecast.2004.10.001
- Teunter, R. H., Syntetos, A. A. & Babai, M. Z. (2011). Intermittent demand: Linking forecasting to inventory
  obsolescence. *European Journal of Operational Research*, 214(3), 606–615. doi:10.1016/j.ejor.2011.05.018
- Hyndman, R. J., Koehler, A. B., Snyder, R. D. & Grose, S. (2002). A state space framework for automatic
  forecasting using exponential smoothing methods. *International Journal of Forecasting*, 18(3), 439–454.
- Ansari, A. F. et al. (2025). Chronos-2: from univariate to universal forecasting. arXiv:2510.15821.
- Das, A., Kong, W., Sen, R. and Zhou, Y. (2024). A decoder-only foundation model for time-series forecasting.
  *ICML 2024*. arXiv:2310.10688.
- Auer, A., Podest, P., Klotz, D., Böck, S., Klambauer, G. and Hochreiter, S. (2025). TiRex: zero-shot
  forecasting across long and short horizons with enhanced in-context learning. *NeurIPS 2025*.
  arXiv:2505.23719.
- Goswami, M., Szafer, K., Choudhry, A., Cai, Y., Li, S. and Dubrawski, A. (2024). MOMENT: a family of open
  time-series foundation models. *ICML 2024*, PMLR 235, 16115–16152. arXiv:2402.03885.
- NVIDIA. Kumo Forecast. Code: repository NVIDIA/Kumo-TS, commit ad459475. Model card:
  https://huggingface.co/nvidia/Kumo-Forecast
- Software: Garza, A., Mergenthaler Canseco, M., Challú, C. & Olivares, K. G. (2022). *StatsForecast:
  Lightning fast forecasting with statistical and econometric models*. PyCon Salt Lake City, Utah, US 2022.
  https://github.com/Nixtla/statsforecast

TiRex: Built with technology from NXAI.
