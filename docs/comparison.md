# Model comparison: details

Complement to the [README](../README.md#what-was-compared). Full analysis, in Spanish:
[notebook 05](../notebooks/05_comparativa_modelos.ipynb) (source: `experiments/nb05_comparativa.py`). All
numbers: [`export/comparativa_modelos.csv`](export/comparativa_modelos.csv), one row per model, variant and
percentile (0.833 and validated).

## Protocol details

- **Order-time information.** VN2 allows sales up to *t−1*. For every model, the inventory position (on hand
  and in transit) uses the sales up to *t−1*. The production hybrid uses row features up to
  *t−3* by design (lag 3, a conservative choice); the comparison also runs it with lag 1
  (`experiments/zoo/lagged.py`, same code as `features.py` with the lags shifted). Time-series models receive
  the context up to *t−1* and forecast horizons 1, 2 and 3.
- **Censored demand.** Stock-out weeks are NaN in the context (`protocol.context_panel`). TimesFM interpolates
  them itself; Kumo receives them with `input_mask = 0`. statsforecast needs complete series: stock-outs are
  imputed with the mean of the previous 8 in-stock weeks (past only). With Croston SBA on the validation, this
  gives a bias of −23.6 % against −26.5 % when stock-outs are treated as sales (only 2.7 % of validation weeks
  are stock-outs).
- **From per-step forecasts to the 3-week percentile.** Models with point forecasts (classical, Kumo, the
  benchmark + quantile variant) use recent empirical residuals (26 order weeks whose 3-week demand is known at
  order time), scaled by the mean demand of each series, with three aggregation methods: (a) independent
  sampling per step, (b) sum of per-step quantiles, (c) residuals of the 3-week sum. The method is chosen by
  calibration on the validation (coverage closest to 83.3 % at p = 0.833); (b) wins for all of them. The
  zero-shot models aggregate their own per-step quantiles with (a) or (b), also chosen by calibration. TiRex
  and TimesFM give deciles 0.1–0.9; Chronos-2, 21 levels.
- **Percentile.** Grid 0.60–0.85 in steps of 0.05, plus 0.833, chosen by validation cost. If the minimum falls
  on the lower edge, the grid is extended downwards by 0.05 until it is inside (rule added after phase 1,
  still validation-only). For the hybrid, the quantile model is retrained in each validation window with the
  data before it, with 10 seeds, and the percentile with the lowest **mean** cost is chosen.
- **Calibrated benchmark.** Same benchmark (13-week moving average, seasonal factors computed only with data
  before 10-10-2022), with the weeks of cover chosen on the validation from the grid 2–6: 3 weeks.
- **Hybrid production rules.** `experiments/zoo/production.py` repeats `pipeline.py` batch by batch (WAPE
  against the reference, Evidently drift against the 52 weeks before the champion's cutoff, `monitor.decide`,
  duel on the last 2 weeks, promotion if ≥ 1 % better). With lag 3, seed 42 and the registered version 1 it
  reproduces the published run: same WAPE, drift, decisions, duels and euros.
- **Covariates.** Only for the best validation model that accepts them: Chronos-2 with calendar (week of year,
  holidays, also known for *t*, *t+1*, *t+2*) and product and store hierarchy.
- **Compute (CPU, 599 series per order week).** Chronos-2 6 s (106 s with covariates), TimesFM 2.5 40 s, TiRex
  66 s; 1.8–2.1 GB per process. The hybrid trains in about 5 s per version. Kumo ran on a PC with an RTX 5060
  (torch 2.16.0+cu132; `experiments/kumo_runs.py`, `experiments/kumo_instalacion.md`).

## Why a lower percentile

0.833 = 1 / (1 + 0.2) is the critical ratio when a surplus unit pays holding for **one** week. Following each
unit FIFO on the validation, a surplus unit stays on the shelf about **2 weeks** (1.9–2.3 depending on model
and percentile; a lower bound, as 20–30 % of the units are still unsold at the end). With W ≈ 2 the ratio is
1 / (1 + 0.2 · 2) ≈ 0.71; the fixed point p = b / (b + h·W(p)) gives 0.69–0.72 for every model, against the
0.65–0.70 chosen by validation cost.

The validation gets the direction right but underestimates the size: for the hybrid (lag 3) the validation
curve is almost flat (€10,612 at 0.65 vs. €11,089 at 0.833 over 12 weeks, about €40 per week), while over the
17 batches the same change is worth €8,632 (about €130 per week).

![Choosing the percentile on 2022 validation](img/comparativa/e_validacion_percentil.png)

Effect of the percentile (0.833 → validated, 17 batches): €7,000–13,100 for the hybrid variants and
€10,500–59,500 for the other models.

## Hybrid decomposition (10 seeds, paired by seed, all trained on Linux)

| Effect | Mean (€) |
|---|---:|
| Percentile 0.833 → 0.65 (lag 3 / lag 1) | −8,632 / −8,945 |
| Lag 3 → 1 at p 0.65 | +316 ± 455 (better in 3 of 10 seeds) |
| Retraining vs. frozen at p 0.65 (lag 3 / lag 1) | −1,915 / −1,447 (all seeds) |
| "Weeks since peak" feature, full protocol (chooses p 0.70) | +1,056 (worse in 10 of 10) |

The "weeks since peak" feature (`experiments/zoo/peak.py`) was tested after seeing the January–April 2024
results, as an a-posteriori hypothesis; with the same percentile it saves about €135 at 0.65 (within noise).

## Per period

The calibrated benchmark costs €41,639 in 2023 and €10,184 in January–April 2024. The hybrid (lag 3, p 0.65)
is about €280 ahead in 2023 with all 10 seeds and about €680 behind in January–April 2024 with all 10.

![Cost difference per batch vs the calibrated VN2 benchmark](img/comparativa/d_diferencia_por_lote.png)

## Kumo Forecast

Behind every other model except AutoETS at the validated percentile. Frozen MOMENT-1-large encoder (~340 M parameters) and a trained forecasting head, in two variants (head
trained once before the first batch, or retrained at the start of each batch). Deterministic (fixed seed,
deterministic algorithms), so one run per variant. Validation chooses method (b) and p = 0.75 for both. The
head was trained for 3 epochs fixed a priori; the loss falls in all three epochs in the 20 trainings and still
drops 5–8 % in the last one. 72 rows per variant (70 in 2022, 2 in batch 1) have no data at all in the context
and use the benchmark forecast (0), as for the other models. Early stopping on the 2022 validation is future
work. Environment: Kumo-TS commit ad459475, torch 2.16.0+cu132, RTX 5060.

## From the published run to the new production run

![From the published run to the new production run](img/comparativa/f_cascada_produccion.png)

Published (0.833, version 1 trained on the Mac) €59,453 → all trained in the Linux container with its own
promotions (+€1,250, €60,703) → percentile 0.833 → 0.65 (−€8,294) → new production €52,409 (seed 42), €586
(1.1 %) above the calibrated benchmark.

The €60,703 differs from the €60,076 in the README ("How the project evolved") because they measure different
things. Both are seed 42, all on Linux, at 0.833. The €60,076 keeps the published promotion schedule, so it
isolates the platform (+€623). The €60,703 lets its own monitoring and duels decide the promotions, so it adds
that effect.

## Figures

`python experiments/figuras_comparativa.py` runs the notebook source from the caches and writes the CSV and
figures (a)–(f) in `img/comparativa/`: PDF without title (for LaTeX) and PNG with title. Colours by model type
(Okabe-Ito, plus grey for rules; every pair is distinguishable under protanopia, deuteranopia and tritanopia,
ΔE OKLab × 100 ≥ 8.6) and a marker per type.
