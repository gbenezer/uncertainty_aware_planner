# Uncertainty-Aware Demand and Inventory Planning Tool

CS 6170 AI Capstone, Fall 2026, Northeastern University (Khoury College of Computer Sciences)

**Team:** Gil Benezer, Jeena Shrestha, Tarakaram Yadalla, Vishnu Purohitham
**Project originator:** Pratyush Tyagi

A research prototype that recovers demand hidden by stockouts, forecasts store-product demand 7 days ahead, and attaches an uncertainty range to every estimate. People make the stocking decisions; the system only forecasts and shows how reliable each forecast is.

> [!NOTE]
> **Scope.** This is an offline research prototype on public data. There is no live ERP or ordering connection, no stock, safety-stock, or reorder recommendations, and no pricing decisions. See [Out of scope](#out-of-scope).

## Table of contents

1. [What this builds](#what-this-builds)
2. [Project status](#project-status)
3. [Requirements](#requirements)
4. [Quick start](#quick-start)
5. [From zero to dashboard](#from-zero-to-dashboard)
6. [Repository layout](#repository-layout)
7. [Data](#data)
8. [Experiment design](#experiment-design)
9. [Reproducing the baseline](#reproducing-the-baseline)
10. [Reproducing the final results](#reproducing-the-final-results)
11. [Pipeline reference](#pipeline-reference)
12. [Troubleshooting](#troubleshooting)
13. [Out of scope](#out-of-scope)
14. [Attribution](#attribution)

---

## What this builds

Two AI features, chained so that Feature 2 learns from the demand Feature 1 recovers.

| Feature | Input | Output | Models |
|---|---|---|---|
| **1. Demand imputation** | Hourly sales, hourly stockout flags, covariates (discount, holiday, activity, weather) | Estimated demand for every sold-out hour, with a 95% prediction interval | DLinear 3-Quantile model deployed; 0.025, median, and 0.975 quantile outputs |
| **2. 7-day forecast** | Daily demand (observed plus recovered), past and planned future covariates | Daily forecast per store-product with a 95% prediction interval | DLinear 3-Quantile model deployed; 0.025, median, and 0.975 quantile outputs |

Prediction intervals come directly from the 2.5% and 97.5% outputs of the quantile (pinball-loss) models. No post-hoc calibration is applied in the deployed pipeline. Conformal calibration was evaluated, but it improved coverage only marginally, and time-series data violates the exchangeability assumption that standard conformal methods rely on (see [Conformal calibration](#conformal-calibration)).

A web dashboard (Streamlit) serves the best-performing model. It has an SKU search bar and 4 tabs:

- (a) historical recorded and model-reconstructed demand from the underlying training dataset spanning 28MAR2024 - 25JUN2024, in both hourly and daily aggregate views
- (b) 7-day daily forecast for 26JUN2024 - 02JUL2024
- (c) a table for manually overriding the underlying daily historical demand
- (d) covariate time series

---

## Project status

| Area | State |
|---|---|
| Baseline smoke test, data loading, splits, masks | Working |
| Imputation, forecasting, and evaluation commands | Working (see [Pipeline reference](#pipeline-reference)) |
| Conformal calibration | Evaluated as a separate command; not part of the deployed pipeline or of `pipeline.run` |
| Dashboard demo | Working from committed demonstration data |
| End-of-project data cleanup command | In progress |

---

## Requirements

| Need | Details |
|---|---|
| Python | 3.12 (installed by uv if missing) |
| Laptop (tests, smoke run, small samples) | CPU is enough; the smoke run takes about 10 s |
| `data daily` step | About 16 GB of RAM |
| Full-data runs | Northeastern Explorer cluster, one GPU; the official baseline takes about 6 hours |
| PyTorch build | Linux and Windows get the CUDA 12.8 build (it also runs on CPU-only machines); macOS gets the standard PyPI build (CPU / Apple MPS) |
| Credentials | None. The dataset is public. |

---

## Quick start

The environment is managed with [uv](https://docs.astral.sh/uv/) and pinned in `uv.lock`.

**macOS / Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/gbenezer/uncertainty_aware_planner
cd uncertainty_aware_planner
uv sync --all-groups     # .venv with the project, ruff and pytest
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/gbenezer/uncertainty_aware_planner
cd uncertainty_aware_planner
uv sync --all-groups
```

`uv run <cmd>` runs inside `.venv` without activating it. To activate: `source .venv/bin/activate` (macOS / Linux) or `.venv\Scripts\activate` (Windows).

### Running on the Explorer cluster

Job scripts and environment setup live in `slurm/`. Use a laptop for tests and small samples; use Explorer for full runs. See `slurm/README.md` for module loads and submission examples.

---

## From zero to dashboard

To get from a fresh clone to the demonstration dashboard in a browser:

> [!NOTE]
> **Browser Visualization Doesn't Work with Explorer Cluster.** Because Streamlit requires a browser to display, and our dashboard is not natively available on a public website, this set of steps will only work on a local machine with a browser accessible via terminal. Current evaluation using the cluster hangs after the last step using Firefox with error `Rejecting WebSocket connection with disallowed Origin or Host header`.

**Step 1: Set up the environment.** Follow [Quick start](#quick-start) through `uv sync --all-groups`.

**Step 2: Download and initialize the data directory.**

```bash
uv run python -m uncertainty_aware_planner.data load
uv run python -m uncertainty_aware_planner.data splits
uv run python -m uncertainty_aware_planner.data masks
```

**Step 3: Reconstruct the demonstration data parquet file** from the sub-50 MB parts committed to the repository.

```bash
uv run python -m uncertainty_aware_planner.pipeline.reconstruct_demo_imputation_data
```

**Step 4: Build daily data from the historical hourly data.**

> [!WARNING]
> This step needs about 16 GB of RAM. Close other applications, or run it on a larger machine, to avoid out-of-memory failures.

```bash
uv run python -m uncertainty_aware_planner.data daily \
    --imputed data/processed/imputed_hourly/imp-dlinear-quantile-42.parquet \
    --run-id imp-dlinear-quantile-42
```

**Step 5: Regenerate the forecast file** if `results/dashboard/forecast_7day.csv` is not present.

```bash
uv run python -m uncertainty_aware_planner.pipeline.generate_dlinear_forecast
```

**Step 6: Start the dashboard** and open the URL Streamlit prints.

```bash
uv run streamlit run dashboard/app.py
```

---

## Repository layout

```
uncertainty_aware_planner/
├── LICENSE
├── README.md
├── MODEL_CARD.md
├── WALKTHROUGH.md
├── RELEASE_PLAN.md
├── pyproject.toml        project metadata
├── uv.lock               pinned environment
├── contracts/            FROZEN in week 7. CONTRACTS.md (shared tables), schemas, interfaces
├── configs/
│   ├── data.yaml, splits.yaml, conformal_prediction.yaml, baseline_smoke.yaml
│   ├── evaluation/           published_targets.yaml
│   ├── experiments/          end-to-end experiment definitions for pipeline.run
│   ├── imputation_models/    DLinear, TimesNet, ImputeFormer (quantile and median variants)
│   └── forecasting_models/   DLinear (baseline, plus, quantile, moving-average variants), TFT
├── src/uncertainty_aware_planner/
│   ├── data/         load, clean, masks, splits, daily aggregation, PyPOTS arrays, dataset class; has its own README
│   ├── models/
│   │   ├── imputation/    DLinear baseline and quantile, TimesNet quantile, ImputeFormer quantile, PyPOTS quantile loss
│   │   └── forecasting/   DLinear, DLinear quantile, TFT, dense windows, forecast table
│   ├── uq/           conformal.py (evaluated only; not in the deployed pipeline)
│   ├── evaluation/   error, uncertainty and forecast metrics, imputation evaluation helpers, report
│   ├── pipeline/     impute, evaluate_imputation, forecast, evaluate_forecasting, run (orchestration),
│   │                 censored, baseline_smoke, generate_dlinear_forecast,
│   │                 reconstruct_demo_imputation_data, migrate_layout
│   └── utils/        constants, plotting and general helpers
├── dashboard/        Streamlit app
│   ├── app.py, config.py, data.py, models.py, overrides.py, reconstruction.py, styles.py
│   └── sections/     one module each: demand, forecast, covariates, corrections, hourly, imputation
├── models/
│   └── imputation/   trained quantile checkpoints: seed_<n>_dlinear_quantile/ (q002, q050, q098 .pypots)
├── fixtures/         small SYNTHETIC tables that match contracts/CONTRACTS.md
│   ├── raw_series/           train.parquet, eval.parquet
│   └── synthetic_raw_series.py
├── experiments/      per-person scratch space
│   ├── gil/          training, imputation, evaluation and analysis scripts, Slurm submission scripts, baseline CSVs and logs in data/
│   ├── jeena/        DLinear calibration, interval, slice and final-test evaluation
│   ├── tarakaram/    data overview notebook and dataset analysis deck
│   └── vishnu/       DLinear ablation, paper-split runs, paper-style WAPE
├── results/          small committed summaries only (CSV/JSON, figures)
│   ├── conformal/    per-run conformal reports and summary.md
│   ├── dashboard/    forecast_7day.csv
│   ├── forecasting/  ablations, interval and slice evaluations, test ledger, per-experiment project/ and paper/ tables
│   └── imputation/   baseline_log.csv, cv_folds/, pretrained_model_eval/, dataset-authors comparison
├── slurm/            Explorer job scripts (cpu, gpu, array, run_experiment, setup_env), env.sh, job_logs/, README.md
├── tests/            mirrors src/: data/, evaluation/, models/, pipeline/, uq/
├── docs/             proposal, dev contract and notes, feature cards, storyboard, architecture slides,
│                     author repository experiments, dataset analysis deck, dataset license
└── data/             GITIGNORED (except the demonstration parquet parts): raw/, processed/, runs/, hf_cache/
```

The importable Python package is `uncertainty_aware_planner` (underscores, since hyphens cannot appear in imports).

**Design rule:** streams hand off through files that obey `contracts/`, not through each other's code. Evaluation reads prediction tables only. Optional post-hoc conformal calibration can wrap any model's quantile output, but it is not part of the deployed pipeline. Each architecture lives in its own file behind a shared interface.

---

## Data

**Primary dataset:** [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (Dingdong Ltd.), licensed CC BY 4.0.

- 50,000 store-product series, 898 stores, 18 cities, about 863 fresh products
- Roughly 90 training days and 7 evaluation days per series; the calendar used in this project runs 2024-03-28 to 2024-07-02 (last week is test data)
- Hourly sales and hourly out-of-stock flags, plus discount, holiday, activity, and daily weather
- Stores, cities, and products appear only as anonymized codes
- Sales are globally normalized by an undisclosed coefficient, so forecasts are not in real units

**Fields we keep:** codes for city, store, product, and product group; date; daily and hourly sales; hourly stockout flags; discount rate; holiday and activity flags; daily weather. We add no outside data, and we do not try to identify what any code stands for.

**Known gaps:** no prices or costs, no stock on hand, no lead times, no product names, no launch dates. Low-selling products have many zeros and more error.

**Data version.** Raw data is never committed. `configs/data.yaml` records:

- the source,
- the pinned Hub revision,
- the license,
- the first download date,
- the SHA-256 and size of both raw files.

`load` stops if a download does not match those hashes. Each machine also writes its own record to `data/raw/DATA_VERSION.json`, which is gitignored.

If you delete `data/`, run `uv run python -m uncertainty_aware_planner.data load` again to get the same data back. It re-downloads the pinned revision and checks the hashes; the dataset is public, so no credentials are needed. License terms, attribution, and our changes to the data are in `docs/DATASET_LICENSE.md`.

---

## Experiment design

All architectures are compared under identical conditions. These settings live in `configs/splits.yaml`, not in code.

- **Splits:** rolling-origin by time. Train on 4 weeks, evaluate on the next 4 weeks, for 6 cut-off dates chosen at random and fixed in the config. Every split is chronological; random row-level splits are not used, to avoid leakage. The last training week is held out as the calibration set used in the conformal calibration evaluation.
- **Imputation scoring:** non-stockout hours only, since no ground truth exists for censored hours. Stockout (zero-valued) data is excluded from training and metrics.
- **Seeds:** at least 3.
- **Final evaluation:** train on the majority of the official training split and evaluate on the canonical test split (week 15).
- **Hyperparameters:** kept as close to the dataset paper as possible.

### Metrics and targets

- **WAPE**: weighted absolute percentage error, total absolute error divided by total actual demand.
- **WPE**: the signed version of WAPE; it shows the direction of bias.
- **PICP**: prediction interval coverage probability, the share of actual values that fall inside the interval.
- **MPIW**: mean prediction interval width; narrower is sharper.
- **MASE**: mean absolute scaled error, error relative to a naive forecast.

**Two WAPE definitions are in use.** They give different numbers, so always say which one a result uses.

| Definition | How it is computed |
|---|---|
| **Project metric** (used in production) | Take the absolute value of every residual, then sum. |
| **Daily-pooled** (dataset authors) | Sum residuals within each day, take the absolute value of each daily total, then sum. Errors of opposite sign cancel within a day, which lowers WAPE. |

The published targets in the initial targets table below come from the authors' daily-pooled definition. The baseline numbers in [Reproducing the baseline](#reproducing-the-baseline) were also computed with the older daily-pooled evaluation, so they are not directly comparable to results under the project metric.

**Slice:** the low-sales slice is store-product pairs with mean scaled demand below 1, defined as in the dataset authors' repository.

#### Current targets (Week 13)

| Metric | Role | Target |
|---|---|---|
| MASE | Client-requested, domain standard | Lowest among qualifying models |
| PICP | Calibration | Mean above 80%; 95% is the nominal level aimed for by construction |
| MPIW | Sharpness | Lowest among qualifying models |
| WAPE | Error magnitude | Informational given flaws in author methodology and application to censored data |
| WPE | Bias direction | Informational given flaws in author methodology and application to censored data |

**Decision rule:** the model that meets the PICP requirement with the lowest MPIW and MASE. Nothing qualified under the initial targets (given flaws in WAPE and WPE), so the 3-quantile (2.5%, 50%, and 97.5%) DLinear is deployed.

**Acceptance criteria**

1. All models have mean PICP above 80%.
2. Deployed models have the lowest MPIW and MASE.
3. The web interface has an SKU search bar and the 4 tabs described above.

#### Initial targets (superseded)

Kept for reference only. These were set before we found that WAPE and WPE are poor metrics for heavily censored data and that the authors' WAPE pools errors by day (see the callout under [Official baseline number](#official-baseline-number-full-freshretailnet-50k)).

| Metric | Role | Target |
|---|---|---|
| WAPE | Error magnitude | Within 1 SD of published baseline (imputation 29.99%, forecasting 30.60%) |
| WPE | Bias direction | Comparable to baseline (imputation -1.28%, forecasting +4.02%) |
| PICP | Calibration | Mean above 80%; 95% is the nominal level aimed for by construction and conformalization |
| MPIW | Sharpness | Lowest among qualifying models |
| MASE | Client-requested | Informational and tie-breaker |

**Initial decision rule (superseded):** the model that meets the WAPE and PICP requirements with the lowest MPIW, with WPE and MASE as tie-breakers. If nothing qualifies, conformalized DLinear is the reference and is deployed with its performance stated plainly.

**Initial acceptance criteria (superseded)**

1. All models perform within 1 SD of published WAPE across 3 or more folds.
2. All models have mean PICP above 80%.
3. Deployed models have the lowest MPIW.
4. The web interface has an SKU search bar and the 4 tabs described above.

### Leakage checks

The table lists where test information could reach training, and what the code does about each case.

| Risk | What the code does |
|---|---|
| A fold's val window inside its own training data | **Split by date.** Train is the 28 days before the cut-off; val is the 28 days from it (`data/splits.py`, `fold_windows`). `validate_splits` stops if splits overlap, leave the data range, or let a fold touch the calibration or test week. |
| Calibration or test week in imputation training | **Held out.** The last fold ends 2024-06-09. The final imputation model trains on 03-28..06-18, before the calibration week 06-19..06-25 and the test week 06-26..07-02. |
| Fitting on the val window's visible hours (the `leaked` variant) | **Kept apart.** It is logged separately and never used as the official number. The model then sees the evaluation period's sales pattern, though not the hidden hours, and WAPE drops by 3.6 points (42.07% vs 45.69%). |
| True values of hidden hours | **Never passed to `fit`.** Only in-stock hours on fully observed days are hidden, with a fixed seed (`data/masks.py`). Their true values stay in `X_ori`, which PyPOTS `fit` and `predict` do not read. Scoring counts only open-hour days that have hidden hours and no real stockout (`evaluation/error_metrics.py`). |
| Preprocessing fitted across splits | **Nothing is fitted.** Discount cleaning uses fixed constants. Covariates are scaled within each window by that window's own maximum. Sales are not scaled. |
| Duplicate rows | **Rejected.** `validate_calendar` stops on duplicate (store, product, date) rows. |
| Features that encode the label | **Not used.** Stockout flags are not model inputs; stockout hours enter only as missing sales. |
| Overlapping folds | **Open caveat, not leakage.** The six cut-offs fall within 14 days, so folds share days. The ± across folds therefore understates the true uncertainty. |
| Forecasting: observed weather as a "known future" input | **Open risk.** `configs/data.yaml` gives the models the actual weather of the 7 forecast days, as the dataset authors do. A deployed model would only have a weather forecast, so forecast errors are optimistic. |

---

## Reproducing the baseline

**Baseline.** The baseline is the non-quantile DLinear imputation model, with the loss and architecture from the dataset paper repository (Feature Cards 1.1). It uses the same split and metric family as the quantile models:

- **Split:** the six rolling folds in `configs/splits.yaml`.
- **Metric:** WAPE, with WPE for bias. The numbers below currently use the daily-pooled definition (see [Metrics and targets](#metrics-and-targets)).

### Smoke test: one command, laptop CPU, no GPU, no credentials

```bash
uv run python -m uncertainty_aware_planner.pipeline.baseline_smoke
```

It uses the committed SYNTHETIC fixtures, so nothing is downloaded, and takes about 10 seconds. Settings are in `configs/baseline_smoke.yaml`. The run:

1. **Checks the environment, data and split** before training:
   - the Python version against `.python-version`,
   - the fixture SHA-256 hashes against `configs/baseline_smoke.yaml`,
   - `configs/splits.yaml` against the data calendar.

   It stops at the first failure.
2. **Trains the baseline** for 3 seeds × 6 folds, using the same model config, masks and metric as the full-data run.
3. **Compares the result with the log.** Mean WAPE and WPE are checked against the smoke reference rows in `results/imputation/baseline_log.csv`. It prints `MATCH` or `MISMATCH`, and exits with status 1 on a mismatch.

The output ends with:

```
variant     runs  WAPE mean ± sd   WPE mean ± sd     reference WAPE             status
not_leaked    18  0.3076 ± 0.0274  -0.2436 ± 0.0608  0.3076 (commit cfe9d50)    MATCH
leaked        18  0.3202 ± 0.0628  -0.2722 ± 0.0852  0.3202 (commit cfe9d50)    MATCH
```

Run it twice and the numbers are identical: seeds are set before every model build, and torch runs in deterministic mode. Each run writes a run log to `data/runs/baseline_smoke/` with the commit, environment, hashes, and per-run results. These are synthetic-data numbers that check the pipeline; they are not the official baseline.

> [!NOTE]
> The smoke test does not use the project WAPE metric. It uses daily pooling, which deflates WAPE (see [Metrics and targets](#metrics-and-targets)).

### Official baseline number (full FreshRetailNet-50K)

| Variant | WAPE, mean ± sd | WPE, mean ± sd | Runs | Commit |
|---|---|---|---|---|
| **not_leaked** (official): fit on the fold's train window | **45.69% ± 6.97** | −34.02% ± 12.56 | 9 seeds × 6 folds | `5709f5b` |
| leaked (reference only): fit on the val window's visible hours | 42.07% ± 8.05 | −26.01% ± 17.95 | 9 seeds × 6 folds | `5709f5b` |

> [!IMPORTANT]
> The official baseline (45.69%) is well above the published imputation figure (29.99%), so it does not meet initial acceptance criterion 1 (superseded; see [Current targets](#current-targets-week-13)). These numbers come from ad-hoc experimental scripts that are liable to break, and from the older daily-pooled WAPE evaluation. The gap exists because the authors pool errors on a per-day basis, so errors partially cancel in their imputation evaluation and absolute error is deflated. WAPE and WPE are also known to be poor metrics for heavily censored data, which is why the field standard is mean absolute scaled error (MASE). The initial model-selection criteria were developed before these two facts were understood.

Each row of `results/imputation/baseline_log.csv` records the commit, the model config and its SHA-256, the data revision and file SHA-256s, the split config SHA-256, the seeds, the hardware, and the source CSV (`experiments/gil/data/seventh_dlinear_baseline_experiment.csv`).

To regenerate the official number, run this on Explorer (one GPU, about 6 hours) from the repository root:

```bash
uv run python -m uncertainty_aware_planner.data load    # downloads the pinned revision and checks its SHA-256
uv run python -m uncertainty_aware_planner.data masks   # writes data/processed/eval_masks.parquet
mkdir -p experiments/gil/job_logs
# the script skips (seed, fold) pairs already in its results CSV, so move the logged one aside first
mv experiments/gil/data/seventh_dlinear_baseline_experiment.csv experiments/gil/data/seventh_dlinear_baseline_experiment.logged.csv
sbatch experiments/gil/submission_script.sh
```

### Hardware sensitivity

Reruns of the same seed on Explorer have given identical numbers: seed 86400, fold 1 is 0.51325065 in each of `first_` to `fourth_dlinear_baseline_experiment.csv`.

Other hardware takes a different training path. We re-ran seed 86400, fold 1 on a laptop CPU:

| Variant | Laptop CPU | Logged on GPU |
|---|---|---|
| not_leaked | 42.93% | 42.31% |
| leaked | 49.83% | 43.25% |

Both differences are within the spread across seeds on that fold: 34.6% to 67.4% for not_leaked. Compare full-data numbers on Explorer GPUs only. The smoke test is the exact run-twice check.

---

## Reproducing the final results

The final report's results tables (Section 7) come from two experiments, one per feature. The smoke-test subset is not defined in the rubric, so we use a single cross-validation fold as a stand-in.

### Imputation results

From the repository root on Explorer, after [Quick start](#quick-start) and the data commands under [Pipeline reference](#pipeline-reference):

```bash
mkdir -p experiments/gil/job_logs
sbatch experiments/gil/submission_script_evaluate_imputation.sh
```

It trains and scores every imputation config on all seeds and folds, and writes `results/imputation/cv_folds/`.

> [!CAUTION]
> This submission script is informal and AI-generated, and it is liable to break. It runs the full experiment, not the smoke-test subset. For a single fold, use the `evaluate_imputation` command with `--folds 1` in [Imputation (Feature 1)](#imputation-feature-1).

### Forecasting results: one command on the smoke-test subset

```bash
uv run python -m uncertainty_aware_planner.pipeline.reproduce_forecasting
```

The subset is cross-validation fold 1 and seed 2025, plus that seed's final model, which forecasts the calibration and test weeks. The command:

1. **Runs the forecasters trained on recorded sales.** It runs `pipeline.run` for `configs/experiments/dlinear_baseline_censored.yaml`, `dlinear_plus_censored.yaml` and `dlinear_quantile_censored.yaml`, through the forecast stage. On a fresh clone this first downloads the pinned data and builds the censored daily table. That step needs about 16 GB of RAM (see [Daily demand](#daily-demand)).
2. **Rescores the deployed forecaster without retraining it.** It uses the committed test-week table, `data/processed/forecast/imp-dlinear-quantile-42/fc-dlinear-quantile-ma15-42/final_test.parquet`.
3. **Scores everything and compares it with the committed numbers.** Scoring uses `pipeline.evaluate_forecasting`, with the median (`q500`) as the point forecast. Outputs go to `data/runs/reproduce_forecasting/` (gitignored), so the committed results are not overwritten. MASE, WAPE, WPE, PICP and MPIW over all products are compared with `results/forecasting/`. It prints `MATCH` or `MISMATCH` for each model and split, and exits with status 1 on a mismatch.

On a laptop CPU it takes about 7 minutes once the daily table exists. Options:
- `--with-tft` adds the TFT, which is slow without a GPU.
- `--fold` and `--seed` pick another fold or seed.

A value matches when it is within 0.001 or 0.5% of the committed one; for WPE, a signed number near zero, the margin is 0.002.

On a laptop CPU we checked this from scratch: all 33 compared values matched, in 6.6 minutes. Five more values, the 3-quantile DLinear's calibration-week scores, have no committed number to compare with. Most reruns differ from the committed Explorer GPU runs only in about the fifth decimal. The exception is the 3-quantile DLinear's test-week WPE: −2.40% on the laptop against −2.54% committed. Its other metrics on that run matched.

The output ends with:

```
fc-dlinear-quantile-ma15   test    MATCH        mase 0.9151 (committed 0.9151); wape 0.3090 (committed 0.3090); wpe 0.0170 (committed 0.0170); picp95 0.9394 (committed 0.9394); mpiw95 1.9456 (committed 1.9456)

MATCH: 33 of 33 compared values within tolerance (5 without a committed value); outputs in data/runs/reproduce_forecasting
```

**Full experiments.** These write `results/forecasting/<imputation-run-id>/project/`.

```bash
# All 6 folds and 3 seeds of a forecaster trained on recorded sales
# (dlinear_baseline_censored, dlinear_plus_censored, dlinear_quantile_censored or tft_censored)
uv run python -m uncertainty_aware_planner.pipeline.run --experiment configs/experiments/dlinear_baseline_censored.yaml
sbatch slurm/run_experiment.sbatch configs/experiments/tft_censored.yaml   # the TFT, on an Explorer GPU

# Retrain the deployed forecaster. It needs demand_daily/imp-dlinear-quantile-42.parquet:
# Steps 3-4 of "From zero to dashboard"
uv run python -m uncertainty_aware_planner.pipeline.forecast \
    --config configs/forecasting_models/dlinear_forecasting_quantile_ma15_20_epochs.yaml \
    --demand-daily data/processed/demand_daily/imp-dlinear-quantile-42.parquet --seed 42

# Score the deployed forecaster, with the post-hoc conformal check (report Section 7)
uv run python -m uncertainty_aware_planner.uq.conformal \
    --calib data/processed/forecast/imp-dlinear-quantile-42/fc-dlinear-quantile-ma15-42/final_calib.parquet \
    --apply data/processed/forecast/imp-dlinear-quantile-42/fc-dlinear-quantile-ma15-42/final_test.parquet
uv run python -m uncertainty_aware_planner.pipeline.evaluate_forecasting --point q500 \
    --tables data/processed/conformal/imp-dlinear-quantile-42/fc-dlinear-quantile-ma15-42/final_test.parquet

# Disaggregated error analysis (report Section 8)
uv run python experiments/vishnu/forecast_error_analysis.py
```

Committed outputs:
- deployed forecaster's scores: `results/forecasting/imp-dlinear-quantile-42/project/`;
- its conformal check: `results/conformal/imp-dlinear-quantile-42/`;
- the Section 8 breakdown: `results/forecasting/imp-dlinear-quantile-42/error_analysis.csv`.

---

## Pipeline reference

Each stage reads the previous stage's output and writes to `data/` (gitignored). Settings live in `configs/`; models that train take `--seed`. Run these on a laptop for small checks and on Explorer for full runs (`slurm/README.md`). Every run writes a run-log record (data version, git commit, config, seed) so any result can be reproduced.

### Data (once per machine)

See `src/uncertainty_aware_planner/data/README.md`.

```bash
uv run python -m uncertainty_aware_planner.data load      # download + validate the pinned dataset revision
uv run python -m uncertainty_aware_planner.data splits    # fold and final windows
uv run python -m uncertainty_aware_planner.data masks     # in-stock hours hidden for imputation scoring
```

### Imputation (Feature 1)

Each owner's PyPOTS model writes `data/processed/imputed_hourly/<run-id>.parquet` (data README, Step 3). Config options are in `configs/imputation_models/`.

```bash
uv run python -m uncertainty_aware_planner.pipeline.impute \
    --config configs/imputation_models/dlinear_imputation_quantile_median.yaml --seed 42
```

**Imputation evaluation.** Trains each imputation model per CV fold and scores it on the fold's validation split (hidden in-stock hours from `data masks`). One unit is one (seed, fold, config); the default is all seeds, folds 1-6, and every config in `configs/imputation_models/`. Output goes to `results/imputation/cv_folds/` (`units/`, `cv_folds_runs.csv`, `cv_folds_metrics.csv`).

```bash
uv run python -m uncertainty_aware_planner.pipeline.evaluate_imputation \
    --models dlinear_imputation_quantile_median --folds 1 --seeds 42

# Rebuild the combined tables from the per-unit files (run once after the last job)
uv run python -m uncertainty_aware_planner.pipeline.evaluate_imputation --collect-only
```

**Comparison and demo data.**

```bash
# Writes imputed_hourly/imp-none-censored.parquet: just the censored data, with nothing reconstructed,
# for when a comparison is required
uv run python -m uncertainty_aware_planner.pipeline.censored

# Reconstructs the example imputation demonstration data
# (makes data/processed/imputed_hourly/imp-dlinear-quantile-42.parquet)
uv run python -m uncertainty_aware_planner.pipeline.reconstruct_demo_imputation_data
```

### Daily demand

From one imputation run:

> [!WARNING]
> This step may need upwards of 16 GB of RAM, so plan accordingly.

```bash
uv run python -m uncertainty_aware_planner.data daily \
    --imputed data/processed/imputed_hourly/<run-id>.parquet --run-id <run-id>
```

### Forecasting (Feature 2)

One seed and one fold per run. Omit `--fold` for the final model; add `--smoke` for a tiny CPU check. Outputs go to `data/processed/forecast/<imputation-run-id>/<run-id>/`.

Configs in `configs/forecasting_models/`:
- `dlinear_forecasting_baseline.yaml`: a port of the dataset authors' DLinear; runs on CPU in minutes.
- `dlinear_forecasting_plus.yaml`: the improved point forecaster.
- `dlinear_forecasting_quantile*.yaml`: the 3-quantile DLinear. `dlinear_forecasting_quantile_ma15_20_epochs.yaml` is the deployed forecaster.
- `temporal_fusion_transformer.yaml`: the TFT.

```bash
uv run python -m uncertainty_aware_planner.pipeline.forecast \
    --config configs/forecasting_models/dlinear_forecasting_baseline.yaml \
    --demand-daily data/processed/demand_daily/<imputation-run-id>.parquet --seed 2025 --fold 1
```

### Forecast evaluation

WAPE, WPE, MASE, and PICP/MPIW per sales slice, against raw sales on stockout-free days (`CONTRACTS.md` 2.10), with the published targets and the acceptance verdicts. Writes `results/forecasting/<imputation-run-id>/<protocol>/`. Quantile models are scored on their median: add `--point q500`.

```bash
uv run python -m uncertainty_aware_planner.pipeline.evaluate_forecasting \
    --tables "data/processed/forecast/<imputation-run-id>/fc-dlinear-baseline-*/*.parquet" --protocol project
```

### Everything in one command

Skips finished stages. `--dry-run` shows the plan; `--smoke` runs it on fixtures. This does not include running imputation: imputed data must be constructed beforehand, as described in the file docstring, and defaults to censored (not reconstructed) data.

```bash
uv run python -m uncertainty_aware_planner.pipeline.run --experiment configs/experiments/dlinear_baseline_censored.yaml
sbatch slurm/run_experiment.sbatch configs/experiments/dlinear_baseline_censored.yaml   # the same on Explorer
```

### Conformal calibration

Evaluated only; this is not part of `pipeline.run` or of the deployed pipeline. It is split conformalized quantile regression, configured in `configs/conformal_prediction.yaml`. It writes calibrated copies and `conformal.json` (raw vs calibrated PICP/MPIW) to `data/processed/conformal/<imputation-run-id>/<run-id>/` for forecasts and `data/processed/conformal/<run-id>/` for imputation. This approach relies on exchangeability, which time-series data violates by design, and it did not meaningfully improve aggregate coverage, so it is left out of the pipeline.

```bash
# Forecasts
uv run python -m uncertainty_aware_planner.uq.conformal \
    --calib data/processed/forecast/<imputation-run-id>/<run-id>/final_calib.parquet \
    --apply data/processed/forecast/<imputation-run-id>/<run-id>/final_test.parquet
uv run python -m uncertainty_aware_planner.pipeline.evaluate_forecasting --protocol project \
    --tables "data/processed/conformal/<imputation-run-id>/<run-id>/final_test.parquet"   # adds PICP95/MPIW95 (cal)

# Imputation (final model, GPU)
uv run python -m uncertainty_aware_planner.pipeline.impute \
    --config configs/imputation_models/dlinear_imputation_quantile.yaml --seed 86400
uv run python -m uncertainty_aware_planner.uq.conformal \
    --calib data/processed/imputation/<run-id>/final_calib.parquet \
    --apply data/processed/imputed_hourly/<run-id>.parquet

# Report: PICP/MPIW, reliability and ECE by sales slice, no refit
uv run python -m uncertainty_aware_planner.uq.conformal --report data/processed/conformal/<run-id>
```

### Dashboard

The dashboard reads `demand_daily` for the daily views and the imputed hourly parquet for the hourly view. If `results/dashboard/forecast_7day.csv` is not present, regenerate it first.

```bash
uv run python -m uncertainty_aware_planner.pipeline.generate_dlinear_forecast
uv run streamlit run dashboard/app.py
```

### Maintenance

Forecast outputs written before the per-imputation-run layout can be moved with the command below (use `--dry-run` first). End-of-project data cleanup does not have a command yet; it is in progress.

```bash
uv run python -m uncertainty_aware_planner.pipeline.migrate_layout --imputation-run-id imp-none-censored
```

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `data load` stops with a hash mismatch | The download does not match the pinned revision recorded in `configs/data.yaml`. Delete `data/` and run `load` again. |
| `data daily` is killed or runs out of memory | It needs about 16 GB of RAM. Use a larger machine or Explorer. |
| Full-data numbers differ from the logged ones | Different hardware takes a different training path. Compare full-data numbers on Explorer GPUs only (see [Hardware sensitivity](#hardware-sensitivity)). |
| Smoke test prints `MISMATCH` | Check that `uv sync --all-groups` completed and the Python version matches `.python-version`. The run checks the environment and fixture hashes first, so read the first failure it reports. |

---

## Out of scope

- Live ordering, ERP, or store-system integration; streaming data
- Delivery-time or lead-time forecasting
- Stock decisions: no safety stock, reorder points, minimum stock, order amounts, or stock-level charts
- Explanation scores (such as SHAP), "main reasons", per-product past coverage, or low-data flags in the dashboard
- Live weather, private company data, pricing decisions, ranking stores or staff, or de-anonymizing codes

---

## Attribution

Data: FreshRetailNet-50K by Dingdong Ltd. and collaborators, CC BY 4.0. License terms and the changes we make are in `docs/DATASET_LICENSE.md`.

Baselines and model implementations follow the dataset paper (Wang et al., arXiv:2505.16319) and its [baseline repository](https://github.com/Dingdong-Inc/frn-50k-baseline).

AI usage is disclosed in the project proposal (Appendix F).

Claude was used to assist with the update of this README file.
