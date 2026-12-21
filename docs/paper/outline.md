# Paper outline (phase 1)

Status: outline only, no prose. Bibliography: `referencias.bib`. Entries marked "Por verificar"
(`wang2026stability`, `silver2017inventory`, `zaharia2018mlflow`) are not cited until verified.

## 1. Proposed title and draft abstract

**Title.** Policy before model: a cost-based comparison of retrained gradient-boosted trees and time-series
foundation models for weekly replenishment

**Abstract (draft, ~200 words).**
We compare forecasting models for weekly replenishment by the cost they produce, not by their forecast
accuracy. On the VN2 Inventory Planning Challenge data (599 store–product series; €1 per unit of lost sales,
€0.20 per unit and week held, two weeks of lead time), every model feeds the same order-up-to policy and
simulator over 17 batches (67 order weeks, January 2023 – April 2024). We evaluate a hybrid Prophet + XGBoost
model retrained per batch, four time-series foundation models (Chronos-2, TimesFM 2.5 and TiRex zero-shot;
Kumo Forecast with a trained head), four classical methods and the VN2 benchmark rule. The target percentile
of three-week demand is chosen on a 2022 validation period only. Replacing the single-period critical ratio
(0.833) with the validated percentile (0.65) lowers the cost of the hybrid by about €8,600; for every model,
the single-period critical ratio costs more than the gap between that model and the best model at validated
percentiles. With validated percentiles, the hybrid costs €52,227 ± 198 (10 seeds), €5,500–9,000 less
than the zero-shot models, which have the lowest WAPE. The benchmark rule with its weeks of cover chosen on
the same validation costs €51,823, about 0.8 % less than the hybrid.

## 2. Sections: content, figures, tables, references, target length

Figures (a)–(f) are the untitled PDFs in `docs/img/comparativa/`. Captions go below figures and above tables
(`caption` package). Target total: about 11 pages of body text, figures and tables; references not counted.

### 1. Introduction (1.0 page)
- Opening paragraph on the state of the art, with citations: tree-based models dominate retail forecasting
  (M5); time-series foundation models (Chronos, Chronos-2, TimesFM, TiRex, MOMENT) and their evaluation
  (fev-bench); classical methods for intermittent demand (Croston, SBA, TSB); the line of work that evaluates
  forecasts by the decision they lead to rather than by accuracy (Chin et al.; Fukuhara et al.; Elmachtoub &
  Grigas).
- Question: for a weekly order-up-to policy with lost sales, does a tabular model retrained per batch or a
  pretrained time-series foundation model give the lower cost, and how much of the cost depends on the
  policy rather than the model?
- Main message, stated once: for every model, the single-period critical ratio costs more than the gap
  between that model and the best model at validated percentiles (claim 36).
- Contributions: one protocol and one simulator for all models; percentile chosen on validation only; seeds
  for the stochastic model; decomposition of policy, information lag and retraining effects; public code.
- Figures/tables: none. References: `makridakis2022m5`, `ansari2024chronos`, `ansari2025chronos2`,
  `das2024timesfm`, `auer2025tirex`, `goswami2024moment`, `shchur2025fevbench`, `croston1972`,
  `syntetos2005sba`, `teunter2011tsb`, `chin2026accuracy`, `fukuhara2026bridging`, `elmachtoub2022spo`.

### 2. Related work (1.25 pages)
- Forecasting in retail: gradient-boosted trees in M5; hybrid statistical + ML models (Prophet + XGBoost in
  Elorza et al., 2026).
- Time-series foundation models: architectures (encoder and decoder transformers, xLSTM, frozen encoder with
  a trained head) and evaluation on accuracy benchmarks (fev-bench).
- Intermittent demand: Croston, SBA, TSB; exponential smoothing in state-space form (Hyndman et al.).
- Decision-focused evaluation: Chin et al., Fukuhara et al., Elmachtoub & Grigas; inventory with lost sales
  and censored demand (Huh et al. 2009, 2011). The VN2 winner report (Szabłowski) is described here, without
  comparing figures.
- Figures/tables: none. References: `makridakis2022m5`, `elorza2026hybrid`, `taylor2018prophet`, `chen2016xgboost`, `ansari2024chronos`, `ansari2025chronos2`,
  `das2024timesfm`, `auer2025tirex`, `goswami2024moment`, `nvidia2026kumo`, `shchur2025fevbench`,
  `croston1972`, `syntetos2005sba`, `teunter2011tsb`, `hyndman2002ets`, `chin2026accuracy`,
  `fukuhara2026bridging`, `elmachtoub2022spo`, `huh2009lostsales`, `huh2011censored`, `szablowski2026vn2`.

### 3. Data and problem (0.75 page)
- VN2 data: 599 store × product series, weekly sales April 2021 – June 2024, anonymized products and stores,
  CC BY 4.0.
- Costs and timing: €1 per unit of lost sales, €0.20 per unit and week held; order placed before week *k*
  with sales known up to *k−1*, arrives at the start of *k+2*; the stock after ordering must cover weeks
  *k*, *k+1*, *k+2*.
- Censored demand: weeks without stock are unobserved demand, not zero demand.
- Split: training up to 26-12-2022 (validation = last 12 order weeks of 2022); evaluation on 17 batches of
  4 weeks and one of 3 (67 order weeks, January 2023 – April 2024); first 2 weeks excluded from the cost.
- Table 1: cost parameters, timing and data split. References: `vn2dataset`, `huh2011censored`.

### 4. Methods: models and policy (1.5 pages)
- Policy: order = max(0, *S_k* − on hand − in transit); *S_k* is a percentile of three-week demand; the
  single-period critical ratio b/(b+h) = 0.833 as the published choice. The VN2 benchmark rule (13-week
  moving average × seasonal factor, 4 weeks of cover).
- Hybrid: Prophet components as features; Tweedie XGBoost for the weekly mean; quantile XGBoost (pinball
  loss) for *S_k*; features up to *t−3* (lag 3) by design; retrained per batch by monitoring rules
  (WAPE and drift triggers, challenger/champion duel, 1 % promotion threshold).
- Time-series foundation models: Chronos-2 (with and without covariates), TimesFM 2.5, TiRex zero-shot;
  Kumo Forecast (frozen MOMENT encoder + trained head, fixed or retrained per batch). Classical: Croston SBA,
  TSB, AutoETS, seasonal naive, run with statsforecast (software). AutoETS has no seasonal component because
  of a library limitation (no seasonal period above 24); the TSB smoothing constants were not tuned.
- From per-step forecasts to a three-week percentile: own quantiles (zero-shot) or empirical residuals
  (point forecasts), aggregation methods (a)/(b)/(c).
- Table 2: models by type, origin, architecture, input information, retraining. References:
  `taylor2018prophet`, `chen2016xgboost`, `koenker1978quantiles`, `elorza2026hybrid`, `ansari2025chronos2`,
  `das2024timesfm`, `auer2025tirex`, `goswami2024moment`, `nvidia2026kumo`, `syntetos2005sba`,
  `teunter2011tsb`, `hyndman2002ets`, `garza2022statsforecast`, `vn2dataset`, `gama2014drift`.

### 5. Experimental protocol (1.75 pages, including 5.1)
- Five rules: inventory position with sales up to *t−1* for all models (time-series models get context up
  to *t−1*; hybrid features at lag 3, lag 1 tested); censored weeks as NaN or masked (imputation for
  statsforecast); percentile and aggregation method chosen only on the 2022 validation; 10 seeds for the
  hybrid; one simulator for all, checked against the official VN2 benchmark cost and the published run.
- Decisions declared a priori: percentile grid 0.60–0.85 and 0.833; Kumo's 3 training epochs; fallback rule
  for windows without data. Decisions added later and declared as such: grid extension below 0.60 (after
  phase 1, still validation-only); the "weeks since peak" feature (tested after seeing January–April 2024).
- Fairness for the benchmark: weeks of cover (grid 2–6) and benchmark + percentile, chosen on the same
  validation.
- Table 3: validation decisions per model (aggregation method, percentile, validation cost).
- **5.1 Experimental setup and reproducibility.**
  - Environment per model group: hybrid and classical methods in the Airflow container (Linux aarch64,
    xgboost 3.2.0, statsforecast 2.1.1 installed alongside) on the Mac; zero-shot foundation models on the
    Mac CPU (macOS); Kumo on the PC with GPU. (Notebook 05 §7: the classical forecasts were computed with
    `experiments/phase1_runs.py` inside the image, not on macOS.)
  - Mac: MacBook Air, Apple M2 (8 cores: 4 performance, 4 efficiency), 8 GB RAM, macOS 27.0.1.
  - PC (Kumo only): Intel Xeon E5-2697A v4 (2.60 GHz), 64 GB RAM, Ubuntu 24.04.5 LTS, NVIDIA RTX 5060 8 GB
    (driver 595.112.07, torch 2.16.0+cu132, Python 3.11), Kumo-TS commit ad459475.
  - Library versions: Python 3.11.18 everywhere. Container (Airflow 3.4.0 image, read with `pip list`):
    xgboost 3.2.0, prophet 1.6.0 (cmdstanpy 1.3.2), pandas 2.3.3, numpy 2.4.6, scikit-learn 1.9.1, scipy
    1.17.1, MLflow 3.18.1, Evidently 0.7.23, statsforecast 2.1.1. Mac: chronos-forecasting 3.0.0, timesfm
    3.0.2, tirex-ts 1.4.2, torch 2.15.0.
  - Table 4: compute time per model (seconds per order week, GPU needed).
  - Platform sensitivity, one sentence: with the same code, data, seed and promotions, the published system
    costs €56,975 trained entirely on macOS and €60,076 entirely on Linux (percentile 0.833); all hybrid
    results use one environment.
  - Reproducibility statement: public code, commit of the paper, seeds (42 and 1–9), caches of all
    forecasts in `experiments/cache/`, `experiments/figuras_comparativa.py` regenerates figures and CSV.
- References: `vn2dataset`, `garza2022statsforecast`, `nvidia2026kumo`.

### 6. Results (2.5 pages)
- Effect of the policy: percentile 0.833 → validated, per model (Figure b). Hybrid −8,632 € (lag 3),
  −8,945 € (lag 1); others −10,460 to −59,459 €.
- Cost by model with validated percentiles (Figure a, Table 5): calibrated rule 51,823 €; hybrid 52,227 ± 198
  €; zero-shot 57,761–61,271 €; classical 62,648–72,279 €; Kumo 65,618 and 67,212 € (one or two sentences, with
  the undertraining limitation).
- Accuracy vs. cost (Figure c): zero-shot WAPE 0.544–0.548 vs. hybrid 0.563, at higher cost.
- Hybrid decomposition (Table 6): percentile, lag, retraining, "weeks since peak" (declared a posteriori).
- Per period (Figure d): hybrid ahead of the calibrated rule in 2023, behind in January–April 2024, with all
  seeds.
- Deployed system (Figure f): published run 59,453 € → 52,409 € with the validated percentile.
- Prepared sentence on the classical configurations: "AutoETS ran without a seasonal component, because of a
  limitation of the library, and the TSB smoothing constants were not tuned; their costs describe these
  configurations rather than the best that each method can reach." 
- References: none new (cite `vn2dataset` for the benchmark rule if needed).

### 7. Discussion (1.5 pages)
- Accuracy vs. cost: consistent with Chin et al. and Fukuhara et al. (accuracy does not rank models by
  decision cost); state where the setting differs (three-week quantile, lost sales).
- Trees vs. foundation models: consistent with M5 (trees strong on retail data with retraining); compare
  with fev-bench (foundation models ranked by accuracy) and note that here they have the best WAPE but not
  the lowest cost.
- Order-up-to policy with lost sales: relate to Huh et al. (2009); a simple rule with calibrated cover close
  to the models.
- Critical ratio applied to one period: a surplus unit stays about 2 weeks; fixed point 0.69–0.72 vs.
  validated 0.65–0.70; relate to the cost-aware ordering policy of the VN2 winner (Szabłowski), without
  comparing figures.
- The validation does not rank the models either (Table 3): the hybrid is the cheapest model on validation
  (€10,612) but not in the batches, where the calibrated rule is (€51,823 vs. €52,227); the classical methods
  rank ahead of the zero-shot foundation models on validation (Croston SBA €11,267, TSB €11,221 vs.
  €12,088–12,270) and behind them in the batches (€62,648–64,008 vs. €57,761–61,271).
- Platform effect: the same code, data and seed cost €56,975 on macOS and €60,076 on Linux; relate to hidden
  technical debt and environment dependence in ML systems (Sculley et al.).
- The validation underestimates the size of the percentile effect (Figure e): ~480 € over 12 weeks vs.
  ~8,600 € over 17 batches; plausible, unverified explanation (rising demand in the validation period).
- Figures: (e); Table 3. References: `chin2026accuracy`, `fukuhara2026bridging`, `elmachtoub2022spo`,
  `makridakis2022m5`, `shchur2025fevbench`, `huh2009lostsales`, `szablowski2026vn2`, `sculley2015debt`.

### 8. Limitations (0.5 page)
- One dataset, one retailer, anonymized products; 17 batches (67 order weeks).
- VN2 costs fixed and equal for all products.
- Classical configurations: AutoETS without seasonality (library limitation, no seasonal period above 24);
  TSB smoothing constants not tuned.
- Kumo undertrained (3 epochs fixed a priori; loss still falling 5–8 % in the last epoch): the result holds
  for this configuration.
- The validation underestimates the size of the percentile effect; deterministic models have no seed-based
  uncertainty; platform sensitivity of tree models.
- References: `vn2dataset`, `nvidia2026kumo`.

### 9. Conclusion (0.25 page)
- In this setting, for every model the single-period critical ratio costs more than the gap to the best
  model at validated percentiles; with a calibrated policy the retrained tabular model costs less than the
  foundation models and slightly more than a calibrated rule (~0.8 %, mean of 10 seeds; never below it in
  any seed).
- Practical implication: choose the percentile on validation, evaluate by cost; future work (percentile
  chosen inside the pipeline, early stopping for Kumo, other datasets).
- References: none.

## 3. Figures and tables by section

| Section | Figures | Tables |
|---|---|---|
| 3 Data and problem | — | T1 Cost parameters, timing, split |
| 4 Methods | — | T2 Models: type, origin, architecture, information, retraining |
| 5 Protocol | — | T3 Validation decisions; T4 Compute time and environment (5.1) |
| 6 Results | (b) policy vs. model; (a) cost per model; (c) WAPE vs. cost; (d) difference per batch; (f) published → production | T5 Main results; T6 Hybrid decomposition |
| 7 Discussion | (e) validation curves | — |

## 4. Numerical claims and sources

"CSV" = `docs/export/comparativa_modelos.csv`; "§" = section of notebook 05
(`experiments/nb05_comparativa.py`). Costs over the 17 batches unless stated. Uncertainty: s.d. over 10
seeds for the hybrid; "deterministic" = one run, no seed uncertainty (Chronos-2, TimesFM, TiRex,
classical, benchmark and Kumo are deterministic, §11, §13.1).

| # | Claim | Source | Uncertainty |
|---|---|---|---|
| 1 | 599 series; April 2021 – June 2024; 17 batches (16 of 4 weeks, 1 of 3: 67 order weeks); first 2 weeks excluded from the cost | VN2 data; `src/retail/config.py`; `retail.pipeline.batches()`; `experiments/zoo/harness.py` | exact |
| 2 | Simulator reproduces the official VN2 benchmark cost €4,334.0 | `tests/test_policy.py` | exact |
| 3 | Harness reproduces the published costs to the cent: system €59,453, frozen €62,003, benchmark €57,870 | §2 | exact |
| 4 | Calibrated benchmark (3 weeks of cover) €51,823; 2023 €41,639; Jan–Apr 2024 €10,184; WAPE 0.584 | CSV; §9 | deterministic |
| 5 | Hybrid, retrained, lag 3, p 0.65: €52,227 ± 198; 2023 €41,363; 2024 €10,865; WAPE 0.563 ± 0.001 | CSV; §9, §10 | ± s.d., 10 seeds |
| 6 | Hybrid, retrained, lag 1, p 0.65: €52,543 ± 381; WAPE 0.551 ± 0.003 | CSV; §8 | ± s.d., 10 seeds |
| 7 | Hybrid, frozen, lag 3, p 0.65: €54,142 ± 358; lag 1: €53,990 ± 283 | CSV | ± s.d., 10 seeds |
| 8 | Hybrid never below the calibrated rule in 10 seeds; best seed €51,874 | §9 | 10 seeds |
| 9 | Calibrated rule ~0.8 % (€404) below the hybrid mean; 1.1 % (€586) below the production run (seed 42, €52,409) | CSV; §9; `docs/export/` (production batch costs); figure (f) | mean of 10 seeds / single run |
| 10 | Percentile effect (0.833 → 0.65) on the hybrid: −€8,632 (lag 3), −€8,945 (lag 1), all seeds | §10; figure (b) | paired by seed, 10 seeds |
| 11 | Percentile effect for all hybrid variants €6,959–13,080; other models €10,460–59,459 | CSV (0.833 vs. validated rows); figure (b) | deterministic or seed means |
| 12 | Validated percentiles: hybrid 0.65; classical 0.70 (seasonal naive 0.60); Chronos-2/TiRex 0.70; TimesFM 0.75; Kumo 0.75; benchmark + percentile 0.55; no model chooses 0.833 | §7.3, §9, §11, §13.2; CSV | validation decision |
| 13 | Hybrid validation curve nearly flat near the minimum: lag 1 €10,694 at 0.65 vs. €10,704 at 0.70 (€10); lag 3 €10,612 vs. €10,656 (€44) | §7.3; `experiments/cache/phase1/hibrido_val_costes*.csv` | means of 10 seeds; s.d. 50–146 |
| 14 | Zero-shot: Chronos-2 + covariates €57,761, Chronos-2 €60,158, TimesFM 2.5 €61,251, TiRex €61,271; €5,533–9,044 above the hybrid | CSV; §11 | deterministic (hybrid ± 198) |
| 15 | Zero-shot WAPE 0.544–0.548 (lowest of the comparison) vs. hybrid 0.551–0.563 | CSV; §11; figure (c) | deterministic / ± 0.001–0.003 |
| 16 | Covariates lower Chronos-2 by ~€2,400; 106 s vs. 6 s per order week | §11 | deterministic |
| 17 | Foundation models cost 11.5–29.7 % more than the calibrated rule (€57,761–67,212) | CSV | deterministic |
| 18 | Classical (validated): Croston SBA €62,648, seasonal naive €63,775, TSB €64,008, AutoETS €72,279; WAPE 0.600–0.742 | CSV; §8 | deterministic |
| 19 | Kumo: fixed head €65,618 (WAPE 0.624), retrained head €67,212 (WAPE 0.610); below the calibrated rule in 1 of 17 batches | CSV; §13.4 | deterministic, one run per variant |
| 20 | Kumo head loss still falls 5–8 % in the third epoch, in all 20 trainings; 72 fallback rows per variant | §13.1 | exact |
| 21 | Published benchmark (4 weeks) €57,870; with information up to *t−3* €58,069 | CSV; §4 | deterministic |
| 22 | Benchmark + percentile (0.55) €53,527 | CSV; §9 | deterministic |
| 23 | Lag 3 → 1 at p 0.65: +€316 ± 455, better in 3 of 10 seeds | §10 | paired s.d., 10 seeds |
| 24 | Retraining vs. frozen at p 0.65: −€1,915 (lag 3), −€1,447 (lag 1), all seeds | §10 | paired, 10 seeds |
| 25 | "Weeks since peak" (a posteriori): €53,283 ± 415, +€1,056 vs. without, worse in 10 of 10; Jan–Apr +€653 | §12; CSV | paired, 10 seeds |
| 26 | Same feature at equal percentile: −€600 at 0.833, −€135 at 0.65 (within noise) | §12.1 | 10 seeds |
| 27 | Per period: hybrid ~€280 ahead of the calibrated rule in 2023 and ~€680 behind in Jan–Apr 2024, all 10 seeds | §9; figure (d) | 10 seeds |
| 28 | Validation: hybrid €10,612 at 0.65 vs. €11,089 at 0.833 over 12 weeks (~€40/week) vs. ~€130/week over the batches | §9.1; figure (e) | mean of 10 seeds |
| 29 | A surplus unit stays ~2 weeks on the shelf (1.9–2.3, lower bound; 20–30 % unsold at the end); fixed point 0.69–0.72 | §7.4 | censored measure |
| 30 | Stock-outs are 2.7 % of validation weeks; Croston SBA bias −23.6 % (imputed) vs. −26.5 % (stock-outs as sales) | §7.1 | single validation run |
| 31 | Platform: system €56,975 (all macOS) vs. €60,076 (all Linux), seed 42, published promotions, p 0.833 | §3 | single seed |
| 32 | Within one environment, the seed moves the hybrid cost by about ±€250 (p 0.833); 198–381 € at validated percentiles | §5, §10 | s.d. over 10 seeds |
| 33 | Deployed system: €59,453 (published, 0.833) → +€1,250 (all Linux, own promotions) → −€8,294 (percentile) → €52,409; 8 promotions | figure (f); `docs/export/` | single run (seed 42) |
| 34 | Compute (CPU, 599 series per order week): Chronos-2 6 s, with covariates 106 s, TimesFM 2.5 40 s, TiRex 66 s; 1.8–2.1 GB per process; hybrid ~5 s per version | §11 | single measurement |
| 35 | Kumo head training on GPU: 85 s (validation head) to 363 s (last batch head) | `experiments/cache/phase4/kumo_*_entrenamientos.csv` | single measurement |
| 36 | For each of the 17 models with both settings, the percentile effect (cost at 0.833 − cost at the validated percentile) exceeds the gap to the best model at validated settings (calibrated rule, €51,823); smallest margin TimesFM 2.5 (€10,460 vs. €9,428). Table below | CSV (rows "0,833 (ratio crítico)" and "validación 2022") | deterministic rows exact; hybrid rows are means of 10 seeds |
| 37 | Classical methods, one validation pass (12 order weeks, 584 series) on the Mac (macOS, 8 processes for AutoETS): Croston SBA 0.06 s, TSB 0.06 s, seasonal naive 0.05 s, AutoETS 9.0 s per order week. Logged in the container run (107 order weeks): 0.1 s and 4.2 s | measured 21-12-2026 (`experiments/zoo/classical.forecast_origins`); `seconds` column of `experiments/cache/phase1/*.parquet` | single measurement |
| 38 | Kumo inference ≤ 2.2 s per order week (107 order weeks, 599 series), derived from logged step times: start of the "sistema" step − start of the "congelado" step (512 s) − logged training time (275 s); upper bound, includes data loading | `experiments/cache/phase4/kumo_*_entorno.json` (`fecha`), `kumo_congelado_entrenamientos.csv` | derived, upper bound |

| 39 | Validation costs at the chosen setting (12 weeks): hybrid lag 3 €10,612, lag 1 €10,694, benchmark + percentile €11,145, calibrated benchmark €11,168, TSB €11,221, Croston SBA €11,267, Kumo €11,526, Chronos-2 + covariates €11,581, TiRex €12,088, AutoETS €12,215, Chronos-2 €12,261, TimesFM 2.5 €12,270, seasonal naive €13,000; aggregation (b) chosen for all | §7.2, §7.3, §9, §11, §13.2 (Table 3 of the paper) | deterministic / means of 10 seeds |

**Check for claim 36** (costs in €, 17 batches; gap = cost at the validated percentile − €51,823):

| Model | Validated p | Cost at validated p | Cost at 0.833 | Percentile effect | Gap to best | Holds |
|---|---:|---:|---:|---:|---:|---|
| Hybrid, retrained, lag 3 | 0.65 | 52,227 | 60,859 | 8,632 | 404 | yes |
| Hybrid, retrained, lag 1 | 0.65 | 52,543 | 61,488 | 8,945 | 720 | yes |
| Hybrid, retrained, lag 3, weeks since peak | 0.70 | 53,283 | 60,242 | 6,959 | 1,460 | yes |
| Benchmark + percentile | 0.55 | 53,527 | 102,628 | 49,101 | 1,704 | yes |
| Hybrid, frozen, lag 1 | 0.65 | 53,990 | 67,003 | 13,013 | 2,167 | yes |
| Hybrid, frozen, lag 3 | 0.65 | 54,142 | 67,222 | 13,080 | 2,319 | yes |
| Hybrid, frozen, lag 3, weeks since peak | 0.70 | 55,558 | 67,720 | 12,162 | 3,735 | yes |
| Chronos-2 + covariates | 0.70 | 57,761 | 79,726 | 21,965 | 5,938 | yes |
| Chronos-2 | 0.70 | 60,158 | 81,589 | 21,431 | 8,335 | yes |
| TimesFM 2.5 | 0.75 | 61,251 | 71,711 | 10,460 | 9,428 | yes |
| TiRex | 0.70 | 61,271 | 86,481 | 25,210 | 9,448 | yes |
| Croston SBA | 0.70 | 62,648 | 103,612 | 40,964 | 10,825 | yes |
| Seasonal naive | 0.60 | 63,775 | 123,234 | 59,459 | 11,952 | yes |
| TSB | 0.70 | 64,008 | 107,288 | 43,280 | 12,185 | yes |
| Kumo, fixed head | 0.75 | 65,618 | 93,085 | 27,468 | 13,795 | yes |
| Kumo, retrained head | 0.75 | 67,212 | 95,168 | 27,956 | 15,389 | yes |
| AutoETS | 0.70 | 72,279 | 115,970 | 43,690 | 20,456 | yes |

The calibrated rule itself has no percentile; its analogue (4 → 3 weeks of cover) is worth €6,047. Hybrid
0.833 rows are the all-Linux runs with their own promotions (not the published run).

## 5. Table 4 (compute), current content

| Model | Hardware | s per order week | GPU |
|---|---|---:|---|
| Hybrid (train one version) | Mac, Airflow container | ~5 (per version) | no |
| Chronos-2 | Mac CPU | 6 | no |
| Chronos-2 + covariates | Mac CPU | 106 | no |
| TimesFM 2.5 | Mac CPU | 40 | no |
| TiRex | Mac CPU | 66 | no |
| Croston SBA / TSB / seasonal naive | Mac CPU (measured, one validation pass) | 0.05–0.06 | no |
| AutoETS (8 processes) | Mac CPU (measured, one validation pass) | 9.0 | no |
| Kumo (inference) | PC, RTX 5060 | ≤ 2.2, derived from logged step times; head training 85–363 s per head | yes |
| VN2 benchmark | Mac CPU | not recorded (negligible) | no |

The classical forecasts of the results were computed in the container; the times above were measured on
macOS (claim 37).

## 6. Target length

| Section | Pages |
|---|---:|
| Title, abstract | 0.5 |
| 1 Introduction | 1.0 |
| 2 Related work | 1.25 |
| 3 Data and problem | 0.75 |
| 4 Methods | 1.5 |
| 5 Experimental protocol (incl. 5.1) | 1.75 |
| 6 Results | 2.5 |
| 7 Discussion | 1.5 |
| 8 Limitations | 0.5 |
| 9 Conclusion | 0.25 |
| **Total** (without references) | **11.5** |
