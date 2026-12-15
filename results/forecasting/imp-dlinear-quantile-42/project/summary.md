# Forecast evaluation: imp-dlinear-quantile-42, project protocol

- **Truth:** raw recorded sales (`demand_total` of the censored demand_daily) for every model, whatever demand
  history it was trained on. Only target days with no stockout between 06:00 and 22:00 are scored.
- **WAPE** = sum|F - A| / sum|A| and **WPE** = sum(F - A) / sum|A| over all scored rows (the literature
  definition, Dev Contract A.4); each row is one store-product-day, so no errors are netted before the
  absolute value. WPE sign as in the dataset paper: positive = over-forecast, negative = under-forecast.
  **Paper-style WAPE** is the dataset paper's own scoring (the ratio per target day, averaged over the days),
  shown only to compare with its published numbers.
- **Test:** mean ± SD over seeds (number of seeds). **Fold CV:** mean ± SD over all (fold, seed) validation
  runs (number of runs); SD_cv is that SD.
- **Published:** Wang et al. 2025 (arXiv:2505.16319), Table 3. **Pass (A.7.2):** test WAPE <= published +
  SD_cv, with SD_cv from the >= 3-fold cross-validation (Dev Contract, Appendix A.7, item 2).
  **>= 1 SD better:** test WAPE <= published - SD_cv, an optional team goal (not a contract term).
  **Improvement:** (published - test WAPE) / SD_cv. **A.7.2 literal:** |fold CV mean - published| <= SD_cv.
- **PICP / MPIW:** the team functions in `evaluation/uncertainty_metrics.py`: rows with both bounds,
  degenerate intervals (lower = upper, e.g. [0, 0]) left out.
- Metric rows follow `contracts/CONTRACTS.md` §2.10, plus imputation_run_id, protocol, point and n_skipped.
- WAPE, WPE and PICP in percent; MASE and MPIW (normalized sales units) as plain numbers.

## fc-dlinear-quantile-ma15 (imp-dlinear-quantile-42, project, point q500)

| Slice | Test WAPE | Test WPE | Paper-style WAPE | Fold CV WAPE | Published WAPE / WPE | Pass | >= 1 SD better (optional) | Improvement (SD_cv) | A.7.2 literal |
|---|---|---|---|---|---|---|---|---|---|
| all | 30.90 (1) | 1.70 (1) | 30.98 | n/a | 30.60 / 4.02 | n/a | n/a | n/a | n/a |
| low_sales | 39.73 (1) | 4.98 (1) | 40.07 | n/a | 40.35 / 9.16 | n/a | n/a | n/a | n/a |
| high_sales | 24.49 (1) | -0.68 (1) | 24.46 | n/a | 23.61 / 0.36 | n/a | n/a | n/a | n/a |

| Slice | Test MASE | Test PICP95 | Test MPIW95 | Test PICP95 (cal) | Test MPIW95 (cal) |
|---|---|---|---|---|---|
| all | 0.915 | 93.94 | 1.946 | 96.08 | 2.122 |
| low_sales | 0.919 | 95.53 | 1.477 | 97.53 | 1.642 |
| high_sales | 0.906 | 89.37 | 3.293 | 91.90 | 3.502 |
