# Explainability (SHAP)

`notebooks/04_shap.ipynb` (in Spanish) explains both XGBoost models with SHAP (exact TreeSHAP, checked against
XGBoost's own). The global analysis uses the initial champion on the 17 batches, which it never saw; the
January 2024 analysis uses the champion in production at that time (v9), so that January is not explained
with a model that had already seen it. It refers to the **published run** (percentile 0.833,
[`export/v1_p0833/`](export/v1_p0833/)).

![Weight of each feature family](img/shap_familias.png)

- **Moving averages dominate**: more than 40 % of total |SHAP| in the mean model and 56 % in the target-level
  model. The order depends mostly on the recent level of each series.
- **Prophet has a small weight**: 12 % in the mean model and 9 % in the target-level model. The model uses it,
  but on validation it did not improve the error of XGBoost alone, and with less than two years of history
  its yearly seasonality is poorly identified.
- **January 2024**: the target level was in total more than 50 % above the actual 3-week demand (about 22 % in
  December and 30 % in February), and it covered demand 86 % of the time instead of the intended 83 %.
- **The excess comes from features that still reflect December.** In the 10 % of cases with the largest
  excess, moving averages raise the target level by about 30 units over the base value; the calendar lowers
  it by less than 2.
- **Prophet sees the end of the season one or two weeks late**: on 1 January it still pushes the target level
  up (30–50 units in the three series with the largest excess) and only corrects from the 8th.

![January 2024: what raises the target level](img/shap_enero2024.png)

With the validated percentile (0.65) most of that excess disappears: the cost of batches 14–17 goes from
€14,659 to €10,879 ([production](production.md#latest-run-percentile-065)).
