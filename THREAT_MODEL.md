# Threat Model

Uncertainty-Aware Demand and Inventory Planning Tool, CS 6170 AI Capstone, Fall 2026

**Status: draft.** This threat model follows the framework of Papernot, McDaniel, Sinha and Wellman, *SoK: Security and Privacy in Machine Learning* (IEEE EuroS&P 2018), and cites its section numbers as "SoK §x". Following the paper, it treats the **whole data pipeline**, not the model in isolation.

Companion documents: [`MONITORING.md`](MONITORING.md) (detection hooks, referenced as M1 to M16), [`RELEASE_PLAN.md`](RELEASE_PLAN.md) (release and rollback), [`README.md`](README.md) (system description and scope).

---

## 1. System under analysis

Two chained quantile DLinear models. **Feature 1** estimates the demand hidden by stockouts, hour by hour. **Feature 2** forecasts daily demand for 7 days using observed plus recovered demand, with a 95% interval from the 2.5% and 97.5% quantile outputs. People make every stocking decision; the system only forecasts and shows how reliable each forecast is. Outputs are served as published data through a Streamlit dashboard (`RELEASE_PLAN.md` §1).

**What is real today.** An offline prototype on the public FreshRetailNet-50K dataset (CC BY 4.0), with a pinned Hub revision and SHA-256 checks. There is no live ERP, ordering or store-system connection, and no credentials. The threat model describes both the prototype and the planned live deployment, and says which applies to each threat.

**What the data contains.** Store, product and city appear only as anonymized codes. There is no customer-level data and no personal information. The sensitive material is commercial: store-product sales and stockout patterns.

---

## 2. Attack surface (SoK §3.1)

SoK Figure 2 describes the generic pipeline: physical domain, digital representation, model, output analysis, action. Mapped to this system:

| Stage | In this system | Where an adversary can act |
|---|---|---|
| Physical domain and sensors | Store sales and shelf availability, captured by point-of-sale and inventory systems | Falsify or corrupt the capture (wrong stockout flags, bad timestamps) |
| Data collection and storage | Prototype: Hugging Face dataset download. Live: store feeds, weather feed, planned-discount and holiday inputs | Tamper with, inject into, or replace the source |
| Pre-processing | `data load`, cleaning, masks, daily aggregation, covariate scaling, the daily demand table | Alter intermediate files; exploit pipeline logic |
| Training | PyPOTS imputation models, DLinear forecasters, configs, checkpoints | Poison data, corrupt code or dependencies, swap checkpoints |
| Inference | Feature 1 then Feature 2, producing `forecast_7day.csv` | Manipulate input features, including future covariates |
| Output and analysis | Forecast file, dashboard views, manual override table | Tamper with outputs; abuse the override feature |
| Action | A planner reads the forecast and sets stocking | Mislead the human; harm shows up as spoilage or empty shelves |

The paper stresses that adversaries can "manipulate the collection of data, corrupt the model, or tamper with the outputs". All three have a counterpart here.

---

## 3. Trust model (SoK §3.2)

| Actor | Role | Trust | Notes |
|---|---|---|---|
| **Data owner** (retailer, or the dataset publisher in the prototype) | Owns the underlying sales data | Partially trusted | Trusted to supply the data, but its capture systems can be wrong or compromised |
| **System providers** (the project team; authors of PyPOTS, PyTorch and other dependencies; Hugging Face as host) | Build and supply the code, models and data | Partially trusted | Dependencies are pinned in `uv.lock`, yet each is a path for logic corruption |
| **Consumers** (planners, store managers) | Read forecasts, may request overrides | Partially trusted | Honest by default; some may err or abuse override rights. Not trusted with training data |
| **Outsiders** (anyone reading the public repository; upstream data suppliers; weather provider) | Incidental or no access | Untrusted | The repository is public, so committed checkpoints and `forecast_7day.csv` are readable by anyone |

The paper explicitly separates *adversarial* from merely *noisy* or careless actors. Both are modelled, because a careless data pipeline engineer and a malicious insider can produce the same corrupted file.

---

## 4. Adversaries

Capabilities (SoK §3.3) and goals (SoK §3.4) combine into the following archetypes.

| ID | Adversary | Capability | Likely goal | Realism |
|---|---|---|---|---|
| A1 | **Careless actor** (misconfigured job, wrong file, bad feed) | Modify or inject data without intent | Not a goal, but integrity and availability suffer | **High** |
| A2 | **Malicious insider** (planner or store employee with override or planned-input rights) | Training-data injection through overrides; direct input manipulation; black-box access to outputs | Integrity: push forecasts up or down to justify an order or hide a mistake | Medium |
| A3 | **Supply-chain adversary** (tampered dataset revision, dependency or checkpoint) | Training-data modification up to logic corruption (the strongest training-phase capability) | Integrity or availability across the whole pipeline | Low likelihood, high impact |
| A4 | **Outsider with repository access** | White-box access to released checkpoints, read access to published outputs | Curiosity or reconnaissance; extraction of model or data | Medium, low value |
| A5 | **Competitor** | Read access to store-level forecasts if leaked | Confidentiality of commercial information | Low in prototype, rises with a live deployment |

**Inference-phase knowledge.** Because checkpoints are committed to the repository, assume a **white-box** adversary for the model (architecture and parameters known). Because the dashboard publishes only a forecast table and offers no query interface, a **black-box oracle** attacker has little to probe (SoK §5.2).

---

## 5. Threats

Each threat names its SoK category, how it applies, existing controls, gaps, and the monitoring hook that would notice it. Likelihood and impact are qualitative (L/M/H).

### T1. Training-data poisoning through the collection pipeline (integrity; SoK §4.1)

*Adversaries: A1, A2, A3. Likelihood M. Impact H.*

- **Stockout-flag manipulation.** Stockout flags decide which hours are treated as censored and imputed. Flipping flags, or corrupting them by accident, changes how much demand is "recovered" and so changes Feature 2's training target. This is the paper's *label manipulation*: the adversary needs only to alter labelling information, and the paper notes that heuristics targeting the most influential points beat random flipping.
- **Direct input poisoning.** Altered sales, discount or weather rows change what is learned. The paper's online-learning case (Kloft et al.) shows that slowly displacing the data an online or sliding-window model trains on shifts its decision boundary. Our planned retraining on a recent window (`MONITORING.md` R1) has this property.
- **Scale.** The paper's analysis of Kearns et al. says that to hold error to a given ε the adversary's manipulated fraction must stay below roughly ε/(1+ε). Its example: holding error to 10% requires fewer than 10% of points manipulated. A bound on how much of the training data any one source or user can touch is therefore a meaningful control.
- **Existing controls.** Pinned dataset revision; `load` stops on a SHA-256 mismatch; `validate_calendar` rejects duplicate (store, product, date) rows; `validate_splits` blocks leakage; every run logs data version, commit, config and seed.
- **Gaps.** The checks catch tampering with the downloaded files, not corruption that happens before the data reaches us. No range or plausibility checks on flags, discount, or sales values. No outlier filter before training (the defenses in SoK §6.1 rely on poisoned points lying outside the expected distribution).
- **Mitigations to add.** Plausibility checks at load (flag rate per store-product, discount range, non-negative sales); provenance column (observed or recovered); per-source cap on the fraction of training rows it may influence; robust or outlier-trimmed training as a comparison run.
- **Detection.** M6 (censoring rate), M7 (imputed share), M11 (integrity). Note the Week 11 point: a drift detector cannot tell natural drift from poisoning, so unexplained M6 or M7 shifts without matching M5 shifts go to **integrity review (R3)**, not retraining.

### T2. Manual override abuse (integrity; SoK §3.3 *injection*, §4.1)

*Adversary: A2. Likelihood M. Impact M.*

The dashboard lets users override daily historical demand. This is a legitimate, user-facing write path into the data, equivalent to the paper's training-data *modification* capability.

- **Controls.** Overrides are a tracked canary metric (`RELEASE_PLAN.md` §5).
- **Gaps.** No authentication or per-user attribution is described. No bound on how many series one user may change. `MONITORING.md` §4.5 sets the rule that overrides stay out of training and evaluation unless a maintainer admits them, which should be enforced in code, not only in policy.
- **Mitigations to add.** Log who, what, when and the before and after values; rate-limit per user and per store; keep overrides in a separate table; require maintainer review before any override reaches training.
- **Detection.** M8 (override rate), compared with non-released stores.

### T3. Input manipulation at inference (integrity; SoK §5.1, §5.2)

*Adversaries: A2, A4. Likelihood L to M. Impact M.*

At inference, adversaries perturb model inputs to move the output (the paper's *input misprocessing*). Here the model inputs are recent demand history and **planned future covariates** (discount, holiday, activity) plus weather. The most relevant prior work is the paper's treatment of autoregressive models (Alfeld et al.): an adversary who can edit inputs within a budget can steer a time-series forecast to a chosen value, and the problem has efficient solutions. DLinear is a linear model, and the paper notes that models extrapolate linearly outside the training subspace (SoK take-away 5.1), which is what such an attacker would exploit.

- **Realism.** The attack surface is internal (who sets planned discounts, who feeds weather), not a public query interface. The prototype has no such inputs under adversarial control.
- **Mitigations.** Validate inputs against physical and business ranges (SoK take-away 5.2: enforcing domain constraints shrinks the error space); freeze planned covariates when a forecast is issued and hash them with the output; show the covariates used on the dashboard (tab d) so a reviewer can spot an implausible one.
- **Do not rely on gradient masking.** The paper shows that defenses which hide or smooth gradients are evaded by a substitute model (SoK take-away 6.1). We do not claim robustness against crafted inputs.
- **Detection.** M5 on covariates; M3 for intervals that narrow while inputs go out of range.
- **Open question to test.** The paper's closing guidance (take-away 6.2) is that models should be uncertain far from their training data. Our quantile intervals are meant to widen out of range, but the quantile heads are trained independently and may not. **Test it**: push covariates beyond the training range and check that MPIW grows. If it does not, the interval overstates reliability exactly where an attacker would push.

### T4. Corrupted or unavailable features (availability; SoK §3.4)

*Adversaries: A1 mainly. Likelihood H. Impact M.*

The paper notes that models "may also not perform correctly when some of their input features are corrupted or missing", so denying access to features degrades the system. For us: weather or covariate feed missing or late; stale `forecast_7day.csv` shown as current; the `data daily` step running out of memory (it needs about 16 GB); the dashboard failing to start.

- **Controls.** The release plan's rollback to unaugmented historical data; pinned environment; documented memory requirement.
- **Mitigations to add.** Explicit missing-covariate handling with a visible "degraded" banner; forecast file timestamp and hash shown on the dashboard; refuse to display a forecast older than 7 days as current.
- **Detection.** M11 (file age and hash).

### T5. Supply-chain and logic corruption (integrity and availability; SoK §3.3 *logic corruption*)

*Adversary: A3. Likelihood L. Impact H.*

Logic corruption is the strongest training-phase capability and the hardest to defend. Paths: a modified dependency, a tampered dataset revision, a swapped checkpoint, or a compromised training machine (including shared cluster accounts).

- **Controls.** `uv.lock` pins the environment; dataset revision pinned with hashes; run logs record commit, config hash and environment; code review through the repository.
- **Gaps.** The README does not mention a recorded hash for trained checkpoints (`models/imputation/`); confirm whether the run log has one. PyPOTS checkpoints are most likely serialized with Python's pickle format through PyTorch, and loading an untrusted pickle can run arbitrary code (this should be confirmed against the PyPOTS version in `uv.lock`). Cluster credentials and job scripts are not part of the controls above.
- **Mitigations to add.** Record SHA-256 of every checkpoint in the run log and verify on load; load only checkpoints produced by this repository's pipeline; load with weights-only deserialization where the library supports it; require a second reviewer to approve any change to `uv.lock`, `configs/` or `slurm/` (the Knight Capital lesson: no single unreviewed step).
- **Detection.** M11.

### T6. Output tampering (integrity; SoK §3.1 "tamper with the outputs")

*Adversaries: A1, A2. Likelihood L. Impact M.*

Forecast files and daily tables are plain CSV and parquet. Anyone with write access can alter a forecast after it is computed, and the dashboard would display it faithfully.

- **Mitigations to add.** Write a hash and the producing run ID alongside each output; the dashboard verifies the hash and shows the run ID, data version and model version next to every forecast.
- **Detection.** M11.

### T7. Self-poisoning through feedback loops (integrity; SoK §3.3 and §4)

*Adversary: A1, and A2 if overrides are wired in. Likelihood M. Impact M to H.*

The system's own outputs re-enter its training data: Feature 1's recovered demand trains Feature 2, and forecast-driven stocking shapes later stockouts and later censoring. This is not an attacker, but it has an attacker's effect, and an adversary who corrupts Feature 1 gets the corruption amplified by Feature 2. The paper's framing of training-set modification as a mismatch between training and inference distributions (SoK §4) covers it.

- **Controls and mitigations.** See `MONITORING.md` §4.5: provenance tags, observed-only evaluation, the standing censored control dataset, and overrides kept out of training.
- **Detection.** M7 (imputed share), M1 and M2 on observed-only days.

### T8. Confidentiality and privacy (SoK §3.4, §5.2, §6.2)

*Adversaries: A4, A5. Likelihood L. Impact L in prototype, M if live.*

The paper's three confidentiality and privacy attacks, plus one project-specific concern, applied honestly:

| Attack | Applies? | Assessment |
|---|---|---|
| **Membership inference** (is a record in the training set?) | Weakly | The prototype trains on a public dataset, so membership of a row is already public. With private store data it would reveal that a store-product was in the data, a commercial rather than a personal fact |
| **Training-data extraction and model inversion** | Weakly | No personal data, no customer-level records. Reconstructed values would be aggregate sales. The paper itself notes recovered data is often an average representation |
| **Model extraction** (oracle attack) | Weakly | There is no query interface (published-data pattern), so equation-solving extraction (Tramer et al.) has no oracle. The checkpoints are in the public repository anyway, so the model is not a secret |
| **De-anonymization of codes** | Out of scope by design | The README rules out identifying what any store, product or city code stands for. Joining the data with outside sources could still re-identify them, and nothing technical prevents that for a public dataset |

- **Differential privacy is not used.** The data is public, aggregate and anonymized; the paper's take-away 6.3 warns that privacy guarantees for non-convex models need heavy randomization "often at the expense of utility". For a forecasting tool whose value is accuracy, the cost is not justified. **Revisit this decision before any live deployment** with non-public store data.
- **Mitigations if live.** Restrict dashboard and file access to the owning organization; do not commit checkpoints or forecasts trained on private data to a public repository.

### T9. Fairness and accountability (SoK §6.3)

*Not an adversary, but a failure mode the paper ties to the action taken on predictions. Likelihood H. Impact M.*

- **Fairness.** Errors are not uniform. The README states that low-selling products have many zeros and more error. If forecasts are systematically worse (or biased low) for small stores or low-volume items, stocking for them can suffer, and the harm falls on the same groups every time. The release plan already splits canary checks by low-demand and high-demand items; extend that to **store size** as well. Training data also reflects whatever stocking bias existed historically (the paper notes historical data carries inherent biases), and the censoring means demand is least observed where shelves were emptiest.
- **Accountability.** The paper treats explanations of predictions as part of accountability. This project deliberately leaves explanation scores (SHAP, "main reasons") out of scope. That choice limits accountability, and the paper also warns that transparency tools can sharpen attacks. We accept the first cost and note the trade-off. The substitutes are the model card, the recorded provenance on every forecast (data, model, run), and the visible 95% interval.
- **Do not use the system to rank stores or staff** (already out of scope). Making forecast error visible per store is a fairness diagnostic, not a performance review, and should be reported at slice level only.

---

## 6. Risk summary

| ID | Threat | Likelihood | Impact | Main control | Residual |
|---|---|---|---|---|---|
| T1 | Data poisoning (including stockout flags) | M | H | Hashes, validators, plausibility checks (to add) | **High** until plausibility checks and a source cap exist |
| T2 | Override abuse | M | M | Tracked metric; keep out of training | Medium |
| T3 | Input manipulation | L-M | M | Range validation; shown covariates | Medium; no robustness claim |
| T4 | Missing or stale features | H | M | Rollback; degraded banner (to add) | Low-Medium |
| T5 | Supply chain and logic corruption | L | H | Pinning; review; checkpoint hashes (to add) | **High** if it happens, hard to detect |
| T6 | Output tampering | L | M | Output hashes (to add) | Medium |
| T7 | Self-poisoning loops | M | M-H | Provenance, observed-only evaluation | Medium |
| T8 | Confidentiality and privacy | L | L (prototype) | Public data only | Low now; re-assess if live |
| T9 | Fairness and accountability | H | M | Slice reporting; provenance | Medium |

---

## 7. What this model does not claim

- **No guarantee against crafted inputs.** The paper states that defending against adversarial examples "remains largely an open problem". We validate inputs and monitor; we do not claim robustness.
- **No guarantee against poisoning.** The paper notes that bounds on generalization error are often too loose to quantify poisoning impact (SoK take-away 4.1). We reduce exposure and watch for it.
- **No privacy guarantee.** Nothing here is differentially private (see T8).
- **Not covered:** physical and network security of stores, the cluster and developers' laptops; the societal safety questions the paper itself leaves to other work; attacks on the weather provider or Hugging Face beyond what hashes detect.
- **Prototype limits.** Several threats (T2, T3, T6) require a live deployment to exist at all. They are modelled now so that the live release plan does not need to be redesigned.

---

## 8. Controls checklist (to add before any live canary)

1. Plausibility checks on flags, discount and sales at `data load`; fail closed.
2. Provenance tag (observed or recovered) on every training value and every displayed forecast.
3. SHA-256 for every checkpoint, forecast file and daily table; verify on read; show run ID, data version and model version on the dashboard.
4. Override log with attribution and rate limits; overrides never reach training without maintainer review.
5. Input range validation and a test that MPIW widens out of range (T3).
6. Second-reviewer rule for `uv.lock`, `configs/` and `slurm/` changes.
7. Missing-feature "degraded" banner and a 7-day maximum forecast age.
8. Slice reporting by demand level and store size.
9. Re-run this threat model at every release, and whenever a new data source, user role or write path is added.
