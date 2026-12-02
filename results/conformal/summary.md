# Conformal calibration results: 95% intervals, overall and by sales slice

- **Method:** split conformalized quantile regression (`uq/conformal.py`, `configs/conformal_prediction.yaml`),
  alpha = 0.05. Score = max(q025 - y, y - q975); qhat = the ceil((n + 1)(1 - alpha))-th smallest score;
  q025_cal, q975_cal = q025 - qhat, q975 + qhat, clipped at 0.
- **Imputation (hourly):** the final model's masked hours lie only in the calibration week (06-19..06-25). They
  are split by store-product series (50 / 50, seed 6170): one half fits qhat, the other half is the check below.
- **Forecasting (daily, trained on censored demand `imp-none-censored`):** qhat is fitted on the scored
  calibration-week rows of `final_calib` and checked on the scored test-week rows of `final_test` (target days
  with recorded demand and no stockout 06:00-22:00, as in `evaluate_forecasting`).
- **Slices (CONTRACTS.md 2.10):** `low_sales` = store-product pairs with mean scaled demand below 1, as in the
  dataset authors' repository; every other pair is `high_sales`. Read from `data/processed/slices.parquet`, the
  same split the forecast evaluator uses.
- **PICP / MPIW:** the team functions in `evaluation/uncertainty_metrics.py`: rows with both bounds, degenerate
  intervals (lower = upper, e.g. [0, 0]) left out. PICP in percent, MPIW in normalized sales units (per hour for
  imputation, per day for forecasting).
- **Reliability (Dev Contract A.2, Feature 2):** for each bound, the observed share of actuals against its
  nominal level, over all check rows: lower = share with y < lower bound (nominal 2.50%), upper = share with
  y <= upper bound (nominal 97.50%). In percent.
- **ECE:** the mean of |observed - nominal| over the two bounds, as a fraction (0.0100 = 1 percentage point).
- **Seeds:** mean ± SD (ddof = 1) over the seeds of a model; one run is shown without SD.
- **Source:** `results/conformal/<run_id>.json` (fit and overall check, commit 68c16b9) and
  `results/conformal/<run_id>.by_slice.json` (this breakdown, `conformal --report`, commit 56eabc0).
  The `all` rows of the two files agree for every run.
- **Raw PICP vs raw upper share:** they differ only where raw intervals are degenerate. In
  imp-timesnet-quantile-86400, 49,247 of the 394,080 check rows have a degenerate raw interval, so raw PICP is over
  344,833 rows (85.59%) and the raw upper share over all rows (84.86%).

## Findings

- **Overall:** after calibration, TimesNet imputation and the TFT forecasts are close to 95% (TimesNet
  94.94-95.06%, TFT 94.14-95.12%). DLinear quantile imputation does not change (qhat = 0) and stays at
  96.65-97.81%. The DLinear quantile forecast goes from 95.87% to 96.17%.
- **By sales slice:** one qhat for all products corrects the overall coverage but not each slice. After
  calibration, coverage is lower for high-selling products than for low-selling ones in every run:
  - high_sales: TimesNet 91.69-93.09%, TFT 86.69-89.61%, DLinear forecast 93.29%, DLinear imputation
    94.86-95.98%;
  - low_sales: TimesNet 95.79-96.16%, TFT 96.43-97.04%, DLinear forecast 97.17%, DLinear imputation
    97.27-98.49%.
- **Which bound misses:** the upper one.
  - Imputation: actuals are almost never below the lower bound (0.00-0.04%, nominal 2.50%), so almost every
    miss is above the upper bound. With the lower share at 0, its gap alone is 0.025, so ECE cannot drop
    below 0.0125.
  - TFT: before calibration, the lower share (2.35-3.43%) is near its nominal 2.50% and the upper share
    (91.46-94.42%) is below 97.50%. qhat widens both bounds by the same amount, so after calibration the
    lower share drops to 0.59-0.98% and the upper share is still 94.72-95.87%.
- **ECE:**
  - TimesNet: 0.0705-0.0778 raw, 0.0247-0.0253 calibrated.
  - TFT: seed 2025 0.0312 to 0.0183, seed 2027 0.0307 to 0.0234, seed 2026 0.0162 to 0.0169.
  - DLinear quantile forecast: 0.0093 to 0.0092.
  - DLinear quantile imputation: 0.0140-0.0168, unchanged.
- **Width:** calibration raises MPIW for TimesNet from 0.150-0.169 to 0.243-0.257, and for TFT from
  1.510-1.716 to 1.753-1.873.

## Overall check (all products)

| Feature | Model | Runs | qhat | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|
| imputation | TimesNet quantile | 3 | 0.0995 ± 0.0065 | 85.30 ± 0.78 | 95.00 ± 0.06 | 0.157 ± 0.010 | 0.249 ± 0.007 | 0.0747 ± 0.0038 | 0.0250 ± 0.0003 |
| imputation | DLinear quantile | 3 | 0.0000 ± 0.0000 | 97.05 ± 0.66 | 97.05 ± 0.66 | 0.252 ± 0.023 | 0.252 ± 0.023 | 0.0157 ± 0.0015 | 0.0157 ± 0.0015 |
| forecasting | TFT quantile | 3 | 0.1268 ± 0.0319 | 89.89 ± 1.89 | 94.54 ± 0.51 | 1.591 ± 0.109 | 1.806 ± 0.061 | 0.0260 ± 0.0086 | 0.0196 ± 0.0034 |
| forecasting | DLinear quantile | 1 | 0.0208 | 95.87 | 96.17 | 2.099 | 2.131 | 0.0093 | 0.0092 |

## By sales slice (mean ± SD over seeds)

| Feature | Model | Slice | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Cal lower (2.50) | Cal upper (97.50) | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| imputation | TimesNet quantile | all | 85.30 ± 0.78 | 95.00 ± 0.06 | 0.157 ± 0.010 | 0.249 ± 0.007 | 0.00 ± 0.00 | 95.00 ± 0.06 | 0.0747 ± 0.0038 | 0.0250 ± 0.0003 |
| imputation | TimesNet quantile | low_sales | 85.42 ± 0.48 | 95.94 ± 0.19 | 0.107 ± 0.006 | 0.201 ± 0.017 | 0.00 ± 0.00 | 95.94 ± 0.19 | 0.0743 ± 0.0039 | 0.0203 ± 0.0010 |
| imputation | TimesNet quantile | high_sales | 84.95 ± 1.83 | 92.46 ± 0.71 | 0.282 ± 0.036 | 0.379 ± 0.032 | 0.00 ± 0.00 | 92.46 ± 0.71 | 0.0756 ± 0.0088 | 0.0377 ± 0.0035 |
| imputation | DLinear quantile | all | 97.05 ± 0.66 | 97.05 ± 0.66 | 0.252 ± 0.023 | 0.252 ± 0.023 | 0.01 ± 0.02 | 97.05 ± 0.64 | 0.0157 ± 0.0015 | 0.0157 ± 0.0015 |
| imputation | DLinear quantile | low_sales | 97.69 ± 0.69 | 97.69 ± 0.69 | 0.214 ± 0.027 | 0.214 ± 0.027 | 0.01 ± 0.02 | 97.71 ± 0.68 | 0.0147 ± 0.0024 | 0.0147 ± 0.0024 |
| imputation | DLinear quantile | high_sales | 95.33 ± 0.58 | 95.33 ± 0.58 | 0.354 ± 0.013 | 0.354 ± 0.013 | 0.01 ± 0.01 | 95.31 ± 0.57 | 0.0234 ± 0.0028 | 0.0234 ± 0.0028 |
| forecasting | TFT quantile | all | 89.89 ± 1.89 | 94.54 ± 0.51 | 1.591 ± 0.109 | 1.806 ± 0.061 | 0.77 ± 0.20 | 95.31 ± 0.57 | 0.0260 ± 0.0086 | 0.0196 ± 0.0034 |
| forecasting | TFT quantile | low_sales | 91.77 ± 1.86 | 96.73 ± 0.30 | 1.156 ± 0.083 | 1.364 ± 0.037 | 0.41 ± 0.16 | 97.14 ± 0.36 | 0.0167 ± 0.0083 | 0.0124 ± 0.0020 |
| forecasting | TFT quantile | high_sales | 84.50 ± 2.40 | 88.25 ± 1.47 | 2.840 ± 0.184 | 3.073 ± 0.131 | 1.82 ± 0.52 | 90.06 ± 1.51 | 0.0529 ± 0.0114 | 0.0406 ± 0.0086 |
| forecasting | DLinear quantile | all | 95.87 | 96.17 | 2.099 | 2.131 | 0.99 | 97.16 | 0.0093 | 0.0092 |
| forecasting | DLinear quantile | low_sales | 96.89 | 97.17 | 1.528 | 1.557 | 0.76 | 97.94 | 0.0094 | 0.0109 |
| forecasting | DLinear quantile | high_sales | 92.93 | 93.29 | 3.742 | 3.779 | 1.65 | 94.94 | 0.0178 | 0.0171 |

## Per run

### imp-timesnet-quantile-4 (imputation, TimesNet quantile)

qhat 0.1057; 394,520 rows fit qhat, 394,080 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 394,080 | 84.43 | 94.94 | 0.151 | 0.257 | 0.00 | 84.43 | 0.00 | 94.94 | 0.0778 | 0.0253 |
| low_sales | 286,953 | 85.01 | 96.16 | 0.113 | 0.219 | 0.00 | 85.02 | 0.00 | 96.16 | 0.0749 | 0.0192 |
| high_sales | 107,127 | 82.85 | 91.69 | 0.252 | 0.358 | 0.00 | 82.85 | 0.00 | 91.69 | 0.0857 | 0.0415 |

### imp-timesnet-quantile-42 (imputation, TimesNet quantile)

qhat 0.0927; 394,520 rows fit qhat, 394,080 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 394,080 | 85.90 | 94.98 | 0.150 | 0.243 | 0.00 | 85.90 | 0.00 | 94.98 | 0.0705 | 0.0251 |
| low_sales | 286,953 | 85.96 | 95.88 | 0.105 | 0.198 | 0.00 | 85.96 | 0.00 | 95.88 | 0.0702 | 0.0206 |
| high_sales | 107,127 | 85.74 | 92.59 | 0.271 | 0.364 | 0.00 | 85.74 | 0.00 | 92.59 | 0.0713 | 0.0370 |

### imp-timesnet-quantile-86400 (imputation, TimesNet quantile)

qhat 0.1000; 394,520 rows fit qhat, 394,080 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 394,080 | 85.59 | 95.06 | 0.169 | 0.248 | 0.00 | 84.86 | 0.00 | 95.06 | 0.0757 | 0.0247 |
| low_sales | 286,953 | 85.30 | 95.79 | 0.102 | 0.185 | 0.00 | 84.43 | 0.00 | 95.79 | 0.0779 | 0.0210 |
| high_sales | 107,127 | 86.25 | 93.09 | 0.322 | 0.415 | 0.00 | 86.02 | 0.00 | 93.09 | 0.0699 | 0.0345 |

### imp-dlinear-quantile-4 (imputation, DLinear quantile)

qhat 0.0000; 394,520 rows fit qhat, 394,080 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 394,080 | 97.81 | 97.81 | 0.278 | 0.278 | 0.00 | 97.80 | 0.00 | 97.80 | 0.0140 | 0.0140 |
| low_sales | 286,953 | 98.49 | 98.49 | 0.245 | 0.245 | 0.00 | 98.49 | 0.00 | 98.49 | 0.0174 | 0.0174 |
| high_sales | 107,127 | 95.98 | 95.98 | 0.368 | 0.368 | 0.00 | 95.94 | 0.00 | 95.94 | 0.0203 | 0.0203 |

### imp-dlinear-quantile-42 (imputation, DLinear quantile)

qhat 0.0000; 394,520 rows fit qhat, 394,080 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 394,080 | 96.69 | 96.69 | 0.239 | 0.239 | 0.04 | 96.72 | 0.04 | 96.72 | 0.0162 | 0.0162 |
| low_sales | 286,953 | 97.27 | 97.27 | 0.198 | 0.198 | 0.04 | 97.31 | 0.04 | 97.31 | 0.0132 | 0.0132 |
| high_sales | 107,127 | 95.14 | 95.14 | 0.349 | 0.349 | 0.02 | 95.13 | 0.02 | 95.13 | 0.0242 | 0.0242 |

### imp-dlinear-quantile-86400 (imputation, DLinear quantile)

qhat 0.0000; 394,520 rows fit qhat, 394,080 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 394,080 | 96.65 | 96.65 | 0.238 | 0.238 | 0.00 | 96.65 | 0.00 | 96.65 | 0.0168 | 0.0168 |
| low_sales | 286,953 | 97.32 | 97.32 | 0.199 | 0.199 | 0.00 | 97.32 | 0.00 | 97.32 | 0.0134 | 0.0134 |
| high_sales | 107,127 | 94.86 | 94.86 | 0.343 | 0.343 | 0.00 | 94.85 | 0.00 | 94.85 | 0.0258 | 0.0258 |

### imp-none-censored/fc-tft-quantile-2025 (forecasting, TFT quantile)

qhat 0.1407; 198,987 rows fit qhat, 206,562 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 206,562 | 88.76 | 94.37 | 1.510 | 1.753 | 3.43 | 92.18 | 0.98 | 95.35 | 0.0312 | 0.0183 |
| low_sales | 153,208 | 90.28 | 96.43 | 1.092 | 1.329 | 3.29 | 93.57 | 0.49 | 96.92 | 0.0236 | 0.0130 |
| high_sales | 53,354 | 84.37 | 88.45 | 2.708 | 2.969 | 3.82 | 88.19 | 2.40 | 90.84 | 0.0532 | 0.0338 |

### imp-none-censored/fc-tft-quantile-2026 (forecasting, TFT quantile)

qhat 0.0904; 198,987 rows fit qhat, 206,562 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 206,562 | 92.07 | 95.12 | 1.716 | 1.873 | 2.35 | 94.42 | 0.75 | 95.87 | 0.0162 | 0.0169 |
| low_sales | 153,208 | 93.85 | 97.04 | 1.251 | 1.403 | 2.33 | 96.18 | 0.52 | 97.55 | 0.0074 | 0.0102 |
| high_sales | 53,354 | 86.96 | 89.61 | 3.050 | 3.221 | 2.39 | 89.35 | 1.42 | 91.03 | 0.0413 | 0.0378 |

### imp-none-censored/fc-tft-quantile-2027 (forecasting, TFT quantile)

qhat 0.1494; 198,987 rows fit qhat, 206,562 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 206,562 | 88.85 | 94.14 | 1.549 | 1.792 | 2.61 | 91.46 | 0.59 | 94.72 | 0.0307 | 0.0234 |
| low_sales | 153,208 | 91.18 | 96.73 | 1.126 | 1.361 | 2.56 | 93.73 | 0.22 | 96.95 | 0.0191 | 0.0141 |
| high_sales | 53,354 | 82.18 | 86.69 | 2.762 | 3.029 | 2.76 | 84.93 | 1.63 | 88.32 | 0.0641 | 0.0502 |

### imp-none-censored/fc-dlinear-quantile-2025 (forecasting, DLinear quantile)

qhat 0.0208; 198,987 rows fit qhat, 206,562 check rows.

| Slice | n | Raw PICP | Cal PICP | Raw MPIW | Cal MPIW | Raw lower | Raw upper | Cal lower | Cal upper | Raw ECE | Cal ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 206,562 | 95.87 | 96.17 | 2.099 | 2.131 | 1.15 | 97.00 | 0.99 | 97.16 | 0.0093 | 0.0092 |
| low_sales | 153,208 | 96.89 | 97.17 | 1.528 | 1.557 | 0.93 | 97.82 | 0.76 | 97.94 | 0.0094 | 0.0109 |
| high_sales | 53,354 | 92.93 | 93.29 | 3.742 | 3.779 | 1.77 | 94.67 | 1.65 | 94.94 | 0.0178 | 0.0171 |
