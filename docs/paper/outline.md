# Paper outline (phase 1)

Status: outline only, no prose. Bibliography: `referencias.bib`. Entries marked "Por verificar"
(`wang2026stability`, `silver2017inventory`, `zaharia2018mlflow`) are not cited until verified.

## 1. Proposed title and draft abstract

**Title.** The ordering policy matters more than the forecasting model: a cost-based comparison of retrained
gradient-boosted trees, time-series foundation models and classical methods on the VN2 replenishment data

**Abstract (draft, ~195 words).**
We compare forecasting models for weekly replenishment by the cost they produce, not by their forecast
accuracy. On the VN2 Inventory Planning Challenge data (599 store–product series; €1 per unit of lost sales,
€0.20 per unit and week held, two weeks of lead time), every model feeds the same order-up-to policy and the
same simulator over 17 four-week batches (January 2023 – April 2024). We evaluate a hybrid Prophet + XGBoost
model retrained per batch, four time-series foundation models (Chronos-2, TimesFM 2.5 and TiRex zero-shot;
Kumo Forecast with a trained head), four classical methods and the VN2 benchmark rule. The target percentile
of three-week demand is chosen on a 2022 validation period only. Replacing the single-period critical ratio
(0.833) with the validated percentile (0.65) lowers the cost of the hybrid by about €8,600, more than any
change of model. With validated percentiles, the hybrid costs €52,227 ± 198 (10 seeds), €5,500–9,000 less
than the zero-shot models, which have the lowest WAPE. The benchmark rule with its weeks of cover chosen on
the same validation costs €51,823, about 0.8 % less than the hybrid. In this setting, the ordering policy
determines the cost more than the forecasting model.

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
- Main message, stated once: the target percentile of the policy moves the cost more than the choice of model.
- Contributions: one protocol and one simulator for all models; percentile chosen on validation only; seeds
  for the stochastic model; decomposition of policy, information lag and retraining effects; public code.
- Figures/tables: none. References: `makridakis2022m5`, `ansari2024chronos`, `ansari2025chronos2`,
  `das2024timesfm`, `auer2025tirex`, `goswami2024moment`, `shchur2025fevbench`, `croston1972`,
  `syntetos2005sba`, `teunter2011tsb`, `chin2026accuracy`, `fukuhara2026bridging`, `elmachtoub2022spo`.

### 2. Related work (1.25 pages)
- Forecasting in retail: gradient-boosted trees in M5; hybrid statistical + ML models (Prophet + XGBoost in
  Elorza et al.; Mitra et al.).
- Time-series foundation models: architectures (encoder and decoder transformers, xLSTM, frozen encoder with
  a trained head) and evaluation on accuracy benchmarks (fev-bench).
- Intermittent demand: Croston, SBA, TSB; exponential smoothing in state-space form (Hyndman et al.).
- Decision-focused evaluation: Chin et al., Fukuhara et al., Elmachtoub & Grigas; inventory with lost sales
  and censored demand (Huh et al. 2009, 2011). The VN2 winner report (Szabłowski) is described here, without
  comparing figures.
- Figures/tables: none. References: `makridakis2022m5`, `elorza2026hybrid`, `elorza2025perishable`,
  `mitra2022hybrid`, `taylor2018prophet`, `chen2016xgboost`, `ansari2024chronos`, `ansari2025chronos2`,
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
  4 weeks (January 2023 – April 2024).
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
  TSB, AutoETS, seasonal naive, run with statsforecast (software).
- From per-step forecasts to a three-week percentile: own quantiles (zero-shot) or empirical residuals
  (point forecasts), aggregation methods (a)/(b)/(c).
- Table 2: models by type, origin, architecture, input information, retraining. References:
  `taylor2018prophet`, `chen2016xgboost`, `koenker1978quantiles`, `elorza2026hybrid`, `ansari2025chronos2`,
  `das2024timesfm`, `auer2025tirex`, `goswami2024moment`, `nvidia2026kumo`, `syntetos2005sba`,
  `teunter2011tsb`, `hyndman2002ets`, `garza2022statsforecast`, `vn2dataset`, `sculley2015debt`,
  `gama2014drift`.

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
  - Environment per model group: hybrid in the Airflow container (Linux aarch64, xgboost 3.2.0) on the Mac;
    zero-shot foundation models and classical methods on the Mac CPU; Kumo on the PC with GPU.
  - Mac: MacBook Air, Apple M2 (8 cores: 4 performance, 4 efficiency), 8 GB RAM, macOS 27.0.1.
  - PC (Kumo only): Intel Xeon E5-2697A v4 (2.60 GHz), 64 GB RAM, Ubuntu 24.04.5 LTS, NVIDIA RTX 5060 8 GB
    (driver 595.112.07, torch 2.16.0+cu132, Python 3.11), Kumo-TS commit ad459475.
  - Library versions: Python 3.11.18; container: xgboost 3.2.0, prophet, pandas < 3, scikit-learn, MLflow
    3.18.1, Evidently 0.7.23 (Airflow 3.4.0 image); Mac: statsforecast 2.1.1, chronos-forecasting 3.0.0,
    timesfm 3.0.2, tirex-ts 1.4.2, torch 2.15.0. (Pin exact prophet, pandas and scikit-learn versions of the
    container before drafting.)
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
- The validation underestimates the size of the percentile effect (Figure e): ~480 € over 12 weeks vs.
  ~8,600 € over 17 batches; plausible, unverified explanation (rising demand in the validation period).
- Figures: (e). References: `chin2026accuracy`, `fukuhara2026bridging`, `elmachtoub2022spo`,
  `makridakis2022m5`, `shchur2025fevbench`, `huh2009lostsales`, `szablowski2026vn2`.

### 8. Limitations (0.5 page)
- One dataset, one retailer, anonymized products; 17 batches (67 weeks).
- VN2 costs fixed and equal for all products.
- Kumo undertrained (3 epochs fixed a priori; loss still falling 5–8 % in the last epoch): the result holds
  for this configuration.
- The validation underestimates the size of the percentile effect; deterministic models have no seed-based
  uncertainty; platform sensitivity of tree models.
- References: `vn2dataset`, `nvidia2026kumo`.

### 9. Conclusion (0.25 page)
- In this setting the policy (target percentile) determines the cost more than the model; with a calibrated
  policy the retrained tabular model costs less than the foundation models and about the same as a
  calibrated rule.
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
| 1 | 599 series; April 2021 – June 2024; 17 batches of 4 weeks | VN2 data; `src/retail/config.py` | exact |
| 2 | Simulator reproduces the official VN2 benchmark cost €4,334.0 | `tests/test_policy.py` | exact |
| 3 | Harness reproduces the published costs to the cent: system €59,453, frozen €62,003, benchmark €57,870 | §2 | exact |
| 4 | Calibrated benchmark (3 weeks of cover) €51,823; 2023 €41,639; Jan–Apr 2024 €10,184; WAPE 0.584 | CSV; §9 | deterministic |
| 5 | Hybrid, retrained, lag 3, p 0.65: €52,227 ± 198; 2023 €41,363; 2024 €10,865; WAPE 0.563 ± 0.001 | CSV; §9, §10 | ± s.d., 10 seeds |
| 6 | Hybrid, retrained, lag 1, p 0.65: €52,543 ± 381; WAPE 0.551 ± 0.003 | CSV; §8 | ± s.d., 10 seeds |
| 7 | Hybrid, frozen, lag 3, p 0.65: €54,142 ± 358; lag 1: €53,990 ± 283 | CSV | ± s.d., 10 seeds |
| 8 | Hybrid never below the calibrated rule in 10 seeds; best seed €51,874 | §9 | 10 seeds |
| 9 | Calibrated rule ~0.8 % (€404) below the hybrid mean; 1.1 % (€586) below the production run (seed 42, €52,409) | CSV; §9; `docs/export/` (production batch costs); figure (f) | mean of 10 seeds / single run |
| 10 | Percentile effect (0.833 → 0.65) on the hybrid: −€8,632 (lag 3), −€8,945 (lag 1), all seeds | §10; figure (b) | paired by seed, 10 seeds |
| 11 | Percentile effect for all hybrid variants €7,000–13,100; other models €10,460–59,459 | CSV (0.833 vs. validated rows); figure (b) | deterministic or seed means |
| 12 | Validated percentiles: hybrid 0.65; classical 0.70 (seasonal naive 0.60); Chronos-2/TiRex 0.70; TimesFM 0.75; Kumo 0.75; benchmark + percentile 0.55; no model chooses 0.833 | §7.3, §9, §11, §13.2; CSV | validation decision |
| 13 | Hybrid validation curve nearly flat between 0.65 and 0.70 (€10 difference) | §7.3 | below seed s.d. |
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

## 5. Table 4 (compute), current content

| Model | Hardware | s per order week | GPU |
|---|---|---:|---|
| Hybrid (train one version) | Mac, Airflow container | ~5 (per version) | no |
| Chronos-2 | Mac CPU | 6 | no |
| Chronos-2 + covariates | Mac CPU | 106 | no |
| TimesFM 2.5 | Mac CPU | 40 | no |
| TiRex | Mac CPU | 66 | no |
| Classical (statsforecast) | Mac CPU | not recorded | no |
| Kumo (inference) | PC, RTX 5060 | not recorded (head training 85–363 s per head) | yes |
| VN2 benchmark | Mac CPU | not recorded (negligible) | no |

To measure before drafting: classical and Kumo inference time per order week.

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
