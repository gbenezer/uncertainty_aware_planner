# Monitoring Plan

Uncertainty-Aware Demand and Inventory Planning Tool, CS 6170 AI Capstone, Fall 2026

**Status: draft.** Values marked *(provisional)* are proposals. `RELEASE_PLAN.md` lists its thresholds as TBD because no users or user history exist yet, and this document keeps that honesty: it fixes the signals, windows, owners and actions now, and flags every number that must be re-fit once real data exists.

Test coverage is organised around the seven monitoring tests of the ML Test Score (Breck et al., 2017); see §7.

Companion documents: [`RELEASE_PLAN.md`](RELEASE_PLAN.md) (stages, gates, rollback), [`THREAT_MODEL.md`](THREAT_MODEL.md) (adversarial threats; several alerts below are its detection hooks), [`README.md`](README.md) (metrics and data).

---

## 1. Scope and assumptions

- **Serving pattern.** The system is published as data through a dashboard (`RELEASE_PLAN.md` §1). Monitoring therefore watches the published artifacts (`forecast_7day.csv`, the daily demand tables, the dashboard override table) and the pipeline that makes them. There is no live inference endpoint.
- **Prototype reality.** The project is offline on a fixed public snapshot (2024-03-28 to 2024-07-02). Until there is a live feed, every monitor below runs on held-out weeks: the calibration week (2024-06-19 to 06-25) and the test week (2024-06-26 to 07-02) stand in for "recent production data", and the training window stands in for the reference.
- **What is monitored.** Feature 2 (7-day forecast with 95% interval) is the primary subject, because it is what planners see. Feature 1 (demand imputation) is monitored secondarily, because Feature 2 trains on the demand it recovers.
- **Metric roles** follow the README's current targets: MASE and the interval metrics (PICP, MPIW) decide; WAPE and WPE are tracked for information only, because they are poor metrics on heavily censored data and the two WAPE definitions in use give different numbers. State which WAPE definition any reported figure uses.

---

## 2. What we monitor

Every signal has an owner and a defined action. Signals marked **gate** also appear in the canary step checks of `RELEASE_PLAN.md` §3.2, and are evaluated overall and split by low-demand and high-demand items, with released stores compared against non-released stores.

| ID | Signal | Definition | Window | Alert rule *(provisional)* | Needs labels? | Owner |
|---|---|---|---|---|---|---|
| M1 | **Forecast error (MASE)** gate | MASE on stockout-free store-product-days, per demand slice | daily, rolled over 7 days | CUSUM alarm (see §4.3) | Yes | Model maintainers |
| M2 | **Interval coverage (PICP)** gate | Share of actuals inside the 95% interval | 14 days | Warn below 90%; alert below 80% (the README floor). Miss-rate control chart per §4.3 | Yes | Model maintainers |
| M3 | **Interval width (MPIW)** gate | Mean width of the 95% interval | 14 days | Alert if it moves more than 25% from the reference. Too narrow means overconfident, too wide means useless | No (width), Yes (interpretation) | Model maintainers |
| M4 | WAPE and WPE (informational) | Project definition, never daily-pooled | weekly | Track only; never a gate | Yes | Model maintainers |
| M5 | **Input drift** | Two-sample test per covariate (discount, activity, holiday share, weather) against the reference window, plus domain-classifier AUC on the joint covariates | 7 days vs reference | Investigate if KS p < 0.01 on 2 or more covariates, or AUC > 0.70, for 2 consecutive weeks | No | Data pipeline engineers |
| M6 | **Censoring rate** | Share of store-product-hours flagged out of stock; share of zero-sales days; by slice | daily | Investigate if it moves more than 3 standard deviations from its 28-day mean | No | Data pipeline engineers |
| M7 | **Imputed share of demand** | Fraction of daily demand that is reconstructed rather than observed, per store-product | weekly | Investigate if the portfolio median moves more than 10 points | No | Data pipeline engineers |
| M8 | **Manual override rate** gate | Override requests per store per week, and share of series overridden | weekly | Sudden increase vs non-released stores; threshold TBD per release plan | No | Store managers, model maintainers |
| M9 | **Stockout-hour frequency** gate | Stockout hours per store-product, released vs non-released stores | weekly | Increase vs non-released stores; threshold TBD | No | Store managers |
| M10 | **Revenue** gate | Revenue at released vs non-released stores | weekly | Sudden decrease; threshold TBD | n/a | Store managers |
| M11 | **Pipeline integrity** | Data SHA-256 against `configs/data.yaml`; run-log commit, config hash and model version; age of `forecast_7day.csv` | every run | Any mismatch, or forecast file older than 7 days: stop and page | No | Data pipeline engineers |
| M12 | **Numerical validity** | NaN or infinity in training loss, weights or outputs; negative forecasts; **quantile crossing** (the 2.5%, 50% and 97.5% outputs must be ordered) | every training run and forecast file | Any NaN or infinity: stop. Crossing share above 1% of forecasts: alert | No | Model maintainers |
| M13 | **Training/serving skew** | Same example, same feature computed on the training path and the serving path; count of skewed features and of examples per skewed feature | each release, then a weekly sample | Any skewed feature other than the known weather gap: alert | No | Data pipeline engineers |
| M14 | **Staleness** | Age of the deployed model and of each stage output (imputed hourly data, daily demand, forecast file) | daily | Alert above 4 weeks, replaced by the limit from the staleness curve (§7.3) once measured | No | Model maintainers |
| M15 | **Compute performance** | Training time, `data daily` peak RAM (about 16 GB today), forecast generation time, dashboard load time, sliced by data and model version | each run | Alert on more than 25% regression against the previous version | No | Data pipeline engineers |
| M16 | **Prediction bias and quantile calibration** | Signed error (WPE) and the share of actuals falling below each of the 2.5%, 50% and 97.5% outputs, per slice | weekly | Alert if the share below the median is outside 40 to 60%, the lower-tail share is above 5%, or the upper-tail share is below 95% | Yes | Model maintainers |

Notes on specific rows:

- **M3.** The 25% band is a placeholder. Fit it from the spread across the six rolling folds, remembering the README's caveat that the folds overlap, so that spread understates the true uncertainty.
- **M10.** Revenue is not in the dataset (no prices or costs). It is a store-system measure that can only exist once there is a live deployment. In the prototype it is **not measurable**; the release plan should say so rather than imply otherwise.
- **O1 (open).** `RELEASE_PLAN.md` §4.1 lists "predicted stockout frequency" as a shadow metric, but neither the README nor the pipeline defines or computes it. Until the team defines it, M6 (observed stockout flags) is the nearest measurable proxy.
- **M12.** The three quantile outputs come from separately trained checkpoints (`q002`, `q050`, `q098`), so nothing in training forces them to stay ordered. A crossed interval has negative width and breaks M2 and M3 silently. If crossing is found, document the fix (for example sorting the three outputs) and version it with the model.
- **M13.** There are at least two known skews. (1) Observed weather is used for the forecast days in training and scoring, but serving would only have a weather forecast (README open risk): measure and report it rather than just alerting on it. (2) The dashboard has its own `data.py` and `reconstruction.py`; if either recomputes demand from the hourly data, diff-test it against the pipeline's `data daily` output on the same rows. Log run and example identifiers so the comparison is exact.
- **M16.** A model can be unbiased and still bad, but bias on a slice is a cheap canary that works without waiting for a full score, and quantile-level calibration is the natural bias check for an interval forecaster. WPE stays informational for model selection (README); here it is used only as a canary.
- **Interpretation.** A detectable shift is not automatically a harmful one. M5 to M7 raise an *investigation*; only label-based signals (M1, M2) trigger *retraining*. See §4.4.

---

## 3. Who looks, and what makes them look

An alert that nobody reads is the Knight Capital failure (97 emails, none designed as alerts). Therefore:

1. **One alert path.** All signals above write to one weekly monitoring report committed to `results/monitoring/`. Alerts at *alert* level (not *warn*) additionally notify the on-call model maintainer directly.
2. **Named on-call.** One model maintainer is on call each week (rotating). The on-call owns acknowledging every alert within 1 working day and recording the decision in the report.
3. **Weekly review.** The on-call reviews the full report even when nothing fired, and signs it. A report with no sign-off is itself an alert.
4. **Day 30 test.** After a model reaches 100% of stores, the same process continues unchanged. The release does not end monitoring.

---

## 4. Drift

This section is the drift card for **Feature 2, the 7-day forecast**. The imputation model is covered where it feeds Feature 2.

### 4.1 What drifts

**Both distributions can change.** In the notation p(X, y) = p(y | X) p(X):

| Source | Changes | Type | Pattern |
|---|---|---|---|
| Season and weather. The data span only about 97 days (2024-03-28 to 07-02), so one seasonal cycle is never seen. Serving in other months moves temperature and precipitation outside the training range | p(X) | Virtual | Recurring (seasonal) and gradual |
| Observed vs forecast weather. Models are trained and scored with *actual* weather for the forecast days (README, open risk). A deployed system would only have a weather *forecast*, so the serving input differs systematically from the training input | p(X) | Virtual, by construction | Present from day one |
| Holidays and planned events (discount, activity flags) | p(X), and p(y given X) if promotions change how demand responds | Virtual or real | Sudden, recurring |
| Assortment, store openings, local competition, changes in customer behaviour | p(y given X) | **Real** | Sudden or incremental |
| Stockout behaviour. If planners stock differently because of the forecasts, the share of censored hours changes, which changes the imputed share of demand | p(X) and, through imputation, p(y given X) | Mixed | Incremental |
| Upstream vendor or platform changes to the data feed (the Google Flu lesson: someone else changes your inputs without telling you) | p(X) | Virtual | Sudden |

Virtual drift still matters here: it pushes the model into regions it rarely saw during training. Real drift moves the correct answer and cannot be fixed by retraining on more of the old data.

### 4.2 Labels

| Question | Answer |
|---|---|
| Who supplies the true label? | Observed sales from store systems. In the prototype, the held-out weeks of FreshRetailNet-50K |
| How long after the prediction? | Daily totals about 1 day after the target day. A full 7-day forecast is fully scored 7 days after issue. The day-7 forecast therefore has the longest delay |
| Which cases never get a label? | **Stockout hours and days.** Sales there are censored: the true demand is never observed, and scoring uses stockout-free days only (`CONTRACTS.md` 2.10). Also, low-selling series are mostly zeros and give weak labels |
| Bias this causes | Stockouts happen on high-demand days, so the days where an error would matter most are the days we cannot score. Error monitoring will look healthier than reality in exactly the regime that causes harm |

Because labels are late and biased, M5 to M7 (label-free) are the early-warning layer, and M1 and M2 (label-based) are the confirmation layer.

### 4.3 Detectors

**Label-free (early warning).**

- Two-sample Kolmogorov-Smirnov test per covariate, recent 7 days vs the reference window. Reference = the training window of the deployed model. Minimum n: 200 store-product-days per covariate test.
- Domain classifier: train a model to separate reference rows from recent rows. If its AUC is no better than chance (about 0.5), there is no detectable shift. Alert level AUC > 0.70 *(provisional)*.
- Delay: up to the 7-day window plus the weekly report cadence, so about 1 to 2 weeks.

**Label-based (confirmation).** One-sided CUSUM on the daily score, as in the survey:

```
x_t = MASE_t - e0          # e0 = reference MASE on the held-out week (per slice)
g_0 = 0
g_t = max(0, g_{t-1} + x_t - delta)
alarm if g_t > lambda; then reset g_t to 0
```

| Parameter | Value *(provisional)* | Reasoning |
|---|---|---|
| `e0` | MASE on the calibration week, per demand slice | Fill in from the first detector run |
| `delta` | 0.20 × e0 | Size of rise we tolerate as noise |
| `lambda` | 1.5 × e0 | Alarm threshold |
| Minimum n | 500 scored store-product-days per day | Below that, skip the day rather than update `g_t` on noise |
| Slices | low-demand and high-demand tracked separately | A pooled detector can hide a failure in one slice |

**Expected delay.** For a sustained rise of Δ above `e0`, the alarm fires after about `lambda / (Δ − delta)` days. With the values above, a sustained 40% rise alarms in about 8 days, and a sustained doubling in about 2 days, plus the label delay. A fixed per-day cutoff would miss the 40% case entirely if single days stay under it.

**Interval coverage.** Treat each actual falling outside the 95% interval as an error event (nominal rate 5%). Run the control chart from the survey on the running miss rate `p_i` and spread `s_i = sqrt(p_i (1 − p_i) / i)`: *warning* when `p_i + s_i ≥ p_min + 2 s_min`, *out of control* when `p_i + s_i ≥ p_min + 3 s_min`.

**Known limit.** The reference period has no full seasonal cycle, so a legitimate seasonal change will trip these detectors. Refresh `e0` and the reference window at every release, and treat the first seasonal turn as an expected investigation.

### 4.4 Retraining triggers

A retrained model is a new release and takes the same path as any other (`RELEASE_PLAN.md` §2). Retraining is **informed**, not scheduled blindly: a fixed weekly retrain would hide drift by absorbing it without anyone seeing it.

**Trigger R1: performance (retrain).**

```
When    the daily MASE CUSUM (M1), per demand slice, crosses lambda
        (or the miss-rate chart for M2 reaches "out of control")
over    a window of at least 14 days since the current model was released
with    n >= 500 scored store-product-days per day
then    page the on-call model maintainer; train a candidate on the most
        recent 8 weeks of daily demand (observed plus recovered), in shadow
owner   model maintainers decide; data pipeline engineers supply the data
data    daily demand parquet and covariates; labels = observed sales on
        stockout-free days
gate    the candidate passes the shadow-to-canary gate (RELEASE_PLAN 3.1)
        before it serves any store, with the same per-slice checks
```

**Trigger R2: input shift (investigate, do not retrain).**

```
When    M5 fires (KS on 2+ covariates, or domain AUC > 0.70) or M6/M7
        moves beyond its band
over    two consecutive weekly reports
then    on-call opens an investigation within 1 working day: confirm the data
        source is intact (M11), then judge whether the shift is harmful by
        checking M1 and M2 on the affected slice
owner   data pipeline engineers
gate    none, until the investigation concludes retraining is needed (then R1)
```

**Trigger R3: integrity (stop).** Any M11 mismatch, or an unexplained jump in M6/M7 with no matching change in M5, is treated as a possible data-integrity problem (see `THREAT_MODEL.md`, T1 and T2), not as drift. The pipeline stops and the previous data version is restored per `RELEASE_PLAN.md` §4.

### 4.5 Feedback loops

Our output *does* reach our future data, in three ways:

| Loop | Kind | Mechanism | One way to weaken it |
|---|---|---|---|
| Forecasts, then stocking, then stockouts, then censored sales, then imputation, then training | **Direct** (the model shapes its own future training data), even though the system gives no stocking advice, because people stock using the forecasts | Planners act on forecasts, which changes where and when stockouts happen, which changes what is censored and what gets imputed | Score and evaluate only on observed stockout-free days; keep the censored comparison dataset (`imp-none-censored`) as a standing control |
| Feature 1 output, then Feature 2 training | **Direct, model-on-model** | Feature 2 learns from demand that Feature 1 recovered, so its errors, especially lost tails, are inherited and can compound across retrains | Tag every training value as observed or recovered; never evaluate on recovered values; periodically train Feature 2 on observed-only data as a comparison |
| Manual overrides, then training | **Direct, if wired in** | The dashboard lets users override daily historical demand. If overrides were later used as training data, a few users could steer the model | Overrides are logged and kept out of training and evaluation unless a maintainer reviews and admits them (M8 watches their rate) |
| Store actions, then sales, then forecasts of those stores | **Hidden** (two systems influencing each other through the world) | Forecast-driven stocking changes the demand the next forecast is trained on | Compare released vs non-released stores (already the canary design), which gives an outcome unaffected by our forecasts |

### 4.6 Human approval

A retrained model is approved by the panel of domain experts in inventory stocking and long-term planning plus the model maintainers (`RELEASE_PLAN.md` §3.1), against: the qualitative visualization review, agreement that imputation and forecast quality are acceptable, and no worse M1, M2 and M3 than the current model on each slice. The approver is never the person who ran the retraining alone.

---

## 5. Detector run (gate evidence)

The project gate requires the detector to run at least once, on the held-out test week or on logged inputs, with its output committed.

- **Input.** The test-week forecast tables (see "Forecast evaluation" in the README) and the training-window covariates.
- **Command.** *To be added.* Place the script at `experiments/<owner>/drift_check.py` and make it write `results/monitoring/drift_check_<run-id>.csv` containing, per covariate, the KS statistic and p-value, the domain-classifier AUC, and the daily CUSUM trace with `e0`, `delta`, `lambda` recorded.
- **Result.** *Not yet run.* Once run, paste the headline figures here: the measured `e0` per slice, whether any alarm fired, the day it fired, and the commit hash.

Because the held-out week sits straight after the training window with the same observed weather, expect no alarm. A clean run mainly proves the detector executes end to end. To prove it can *fire*, also run it once on a deliberately shifted copy of the inputs (for example, discounts or weather shifted by a few standard deviations) and commit that output as a positive control.

---

## 6. From alert to action

| Alert | First action | Rollback reference |
|---|---|---|
| M1 or M2 alarm at released stores | Run R1; for affected stores, tell employees to use unaugmented historical data for the coming week | `RELEASE_PLAN.md` §4.2, steps 1 to 4 |
| M3 band breach | Check M5 and M6 for the cause; compare intervals to the previous model version | §4.2 if confirmed |
| M5 to M7 band breach | Run R2 | None unless R1 or R3 follows |
| M8 to M10 gate breach during canary | Hold the next doubling step; investigate | §4.2; re-release only after the three re-release conditions are met |
| M11 mismatch | Run R3; stop the pipeline | §4.1 steps 1 and 2 (roll back the data versions) |
| M12 NaN, infinity or crossing | Block the model from serving; keep the previous version | §4.1 step 3 |
| M13 unexpected skew | Investigate the two code paths; do not release until they agree | None; fix before release |
| M14 stale model or stage output | Re-run the stalled stage; if the model is stale, start R1 | None |
| M15 compute regression | Compare against the previous data, feature and model versions to find the cause | None unless it blocks the pipeline |
| M16 bias or calibration breach | Treat as an early M1 or M2; check M5 to M7 for the cause | §4.2 if confirmed |

A rollback restores a model, not its thresholds or upstream data. Version the alert thresholds with the model that they were fitted to.

---

## 7. Alignment with the ML Test Score (Breck et al., 2017)

The rubric has 28 tests in four sections: Data, Model, Infra and Monitoring. A test earns half a point if it is run manually with the results documented and distributed, and a full point if a system runs it automatically and repeatedly. Points are summed within each section, and the **final score is the minimum of the four section scores**, so the weakest section sets the score. This document is the Monitoring section's evidence.

### 7.1 The seven monitoring tests, mapped

| Rubric test | Our signal | Note |
|---|---|---|
| Monitor 1: dependency changes result in notification | M11, §7.4 | Hash checks catch a changed dataset file, but nobody is *notified* of upstream changes. Add owners per dependency (below) |
| Monitor 2: data invariants hold for inputs | M5, M6, M11 | Needs a written schema first (Data 1): expected ranges and rates for discount, flags, weather and sales |
| Monitor 3: training and serving are not skewed | M13 | The rubric calls this the most important and least implemented test; the weather gap is our known case |
| Monitor 4: models are not too stale | M14 | Needs the staleness curve (§7.3) to set the limit |
| Monitor 5: models are numerically stable | M12 | Includes quantile crossing, specific to this project |
| Monitor 6: no compute regression | M15 | The 16 GB `data daily` step is the obvious slow-leak candidate |
| Monitor 7: prediction quality has not regressed | M1, M2, M3, M16 | Label delay and the stockout bias (§4.2) apply |

### 7.2 Self-assessment (estimate; verify against the repository)

Scores follow the rubric's 0 / 0.5 / 1 convention. They are estimated from the README and release plan only; the team should confirm each one against the code before quoting a figure.

| Section | Test | Pts | Basis |
|---|---|---|---|
| Data | 1 Schema | 0.5 | Calendar and duplicate validators and hash checks run at load; no value-range schema |
| | 2 Features beneficial | 0.5 | Ablations exist in `results/forecasting/` (manual, documented) |
| | 3 Feature cost | 0 | Not assessed |
| | 4 Meta-level requirements | 0 | "Fields we keep" is documented, not programmatically enforced |
| | 5 Privacy controls | n/a | Public, anonymized data with no personal information; revisit if private store data is used |
| | 6 New features quickly | 0 | Not assessed |
| | 7 Feature code tested | 1 | `tests/data/` mirrors `src/` (verify coverage of aggregation and masking code) |
| | **Section total** | **2.0** | |
| Model | 1 Specs reviewed and checked in | 0.5 | Configs in the repository with run logs; confirm a review habit |
| | 2 Offline and online metrics correlate | 0 | No online metrics exist in the prototype |
| | 3 Hyperparameters tuned | 0 | Deliberately kept close to the dataset paper |
| | 4 Staleness impact known | 0 | Not measured (§7.3) |
| | 5 Simpler model not better | 1 | Baseline and moving-average variants are evaluated |
| | 6 Quality on important slices | 1 | Per-slice evaluation, including the low-sales slice |
| | 7 Inclusion tested | 0 | No store-size or region slicing yet (see `THREAT_MODEL.md` T9) |
| | **Section total** | **2.5** | |
| Infra | 1 Training reproducible | 1 | Seeds, deterministic mode and a run-twice smoke test |
| | 2 Model specs unit tested | 1 | `tests/models/` (verify) |
| | 3 Pipeline integration tested | 1 | `pipeline.run --smoke` on fixtures |
| | 4 Quality validated before serving | 0.5 | Gate defined in the release plan, not automated |
| | 5 Debuggable on one example | 0 | No single-example trace tool |
| | 6 Canary before serving | 0 | Designed in the release plan, not yet exercised |
| | 7 Rollback works | 0 | Designed; becomes 0.5 once the timed rehearsal is recorded in the release plan |
| | **Section total** | **3.5** | |
| Monitoring | 1 Dependency notification | 0.5 | Pinned revision and hashes detect a changed source |
| | 2 Data invariants | 0.5 | Validators on training data only |
| | 3 Skew | 0 | |
| | 4 Staleness | 0 | |
| | 5 Numerical stability | 0 | |
| | 6 Compute regression | 0 | |
| | 7 Quality regression | 0 | Offline evaluation only |
| | **Section total** | **1.0** | |

**Estimated score: 1.0** (the minimum), in the rubric's "(0, 1]: not totally untested, but worth considering serious holes in reliability" band. That matches the task at hand: Monitoring is the weakest section, so it is where effort raises the score.

**Target for the capstone.** The rubric says different systems at different stages may reasonably aim at different points. For an offline prototype, aim for the "(2, 3] reasonably tested" band by *automating* M12 (Monitor 5), M14 (Monitor 4), M16 (Monitor 7) and a schema check feeding M5 and M6 (Monitor 2). That lifts Monitoring to about 3. After that the Data section (2.0) becomes the binding minimum, and the cheapest gains there are a written schema (Data 1) and a documented feature-cost note (Data 3).

### 7.3 Staleness curve (Model 4)

The six rolling folds already give the data for the rubric's "age-versus-quality curve": evaluate a model trained at an earlier cut-off on progressively later weeks and plot MASE and PICP against model age. Use it to (a) set the M14 limit, (b) decide how often R1 retraining can be allowed, and (c) check the claim in §4.4 that scheduled retraining would hide drift. The folds overlap by design, so report the curve with that caveat.

### 7.4 Dependencies and who watches them (Monitor 1)

The rubric warns against assuming an upstream owner will notice problems that matter to *us* (its Section VII.B): a supplier validates for its own needs, not ours. For each dependency, a named person subscribes to its announcements and reviews any change before it reaches a release.

| Dependency | What a change could do | Watcher |
|---|---|---|
| FreshRetailNet-50K on the Hub (pinned revision) | Different rows or flag semantics | Data pipeline engineers |
| PyPOTS, PyTorch and other packages in `uv.lock` | Changed numerics or checkpoint format | Model maintainers |
| Weather source (live deployment only) | Different units, coverage or update time | Data pipeline engineers |
| Store systems feeding sales and stockout flags (live deployment only) | Changed definition of a stockout hour | Store managers with data pipeline engineers |

---

## 8. Open items

1. Fit every *(provisional)* number from real post-release data. Until then, the band widths and the 25%, 10-point and 3-sigma rules are placeholders.
2. Define "predicted stockout frequency" (M12) or drop it from the release plan.
3. Decide how revenue (M10) would be obtained, or state that it is out of reach for the prototype.
4. Measure the weather gap: re-score the forecast with a lagged or noised weather input to estimate how optimistic the current error numbers are (README open risk).
5. Run the detector (§5), commit the output, and fill in `e0`.
6. Write the input schema (expected ranges and rates per feature) that M5, M6 and the rubric's Data 1 and Monitor 2 all depend on.
7. Check for quantile crossing in the existing forecasts and checkpoints (M12), and diff-test the dashboard's demand reconstruction against `data daily` (M13).
8. Compute the staleness curve from the six folds (§7.3) and use it to replace the provisional 4-week limit.
9. Confirm the self-assessment scores in §7.2 against the code before quoting the overall figure.
