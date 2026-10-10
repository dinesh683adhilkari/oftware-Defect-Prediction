# Predicting Software Defects Using Machine Learning and Repository-Based Software Metrics

### A Cross-Dataset Empirical Study

> **Project status: Phases 1-11 complete. Methodology FROZEN 2026-09-05.
> Final models frozen; sealed test partitions opened once and closed.**
>
> The **fifteen** methodological decisions governing the study are recorded in
> [`reports/eda/phase3_methodology_freeze.md`](reports/eda/phase3_methodology_freeze.md),
> mirrored in [`src/sdp/policy.py`](src/sdp/policy.py), and enforced by
> `tests/test_policy.py`.
>
> One model family — **random forest** — was selected globally by pooled
> out-of-fold average precision (Decision 15), then fitted separately per
> project with its own threshold. Those five fitted pipelines live in
> [`experiments/final/models/`](experiments/final/) and are **frozen**: nothing
> in this repository may retrain, retune or re-evaluate them.
>
> A web application (FastAPI + React) serves those frozen models for
> demonstration. See §16 and §17. It predicts only — it never trains, tunes,
> re-evaluates, or writes into the research tree.
>
> Still outstanding: public deployment, the thesis write-up and viva materials.
> The release audit for the current state is
> [`reports/final_release_audit.md`](reports/final_release_audit.md).

---

## 1. Project overview

Software defect prediction (SDP) aims to identify which modules of a software
system are most likely to contain faults, so that limited verification effort
(code review, testing, static analysis) can be directed where it is most likely
to pay off. This project trains and evaluates supervised classifiers on static
source-code metrics from five NASA Metrics Data Program (MDP) datasets
distributed through the PROMISE repository, and studies how well such models
transfer between projects.

The emphasis is on **methodological validity**, not leaderboard performance:

- no resampling before splitting, ever;
- no preprocessing fitted on test data;
- no hyperparameter selection on the held-out test set;
- accuracy is never used as the primary metric on imbalanced data;
- every reported number traceable to a logged, re-runnable experiment.

## 2. Research motivation

Verification effort in industrial software is finite and unevenly rewarded:
defects cluster in a minority of modules. If defect-proneness can be predicted
from cheaply-computed static metrics, effort can be allocated before testing
begins. Two questions matter for practice and are under-served by
accuracy-focused reporting:

1. whether such models are useful at all when defective modules are a small
   minority of the data, and
2. whether a model trained on one project retains any value on a different
   project — the situation faced by any team without its own labelled defect
   history.

## 3. Research questions

| ID | Question |
|----|----------|
| **RQ1** | How accurately can machine-learning models predict whether a software module is defective? |
| **RQ2** | Which machine-learning algorithm performs best across the selected datasets? |
| **RQ3** | How does class imbalance affect software-defect prediction performance? |
| **RQ4** | Which software metrics are most influential in predicting defects? |
| **RQ5** | How well do models trained on one software project generalise to another project? |
| **RQ6** | Does feature selection improve predictive performance and/or reduce model complexity? |

## 4. Datasets

**CM1, JM1, KC1, KC2, PC1** (NASA MDP / PROMISE), on a shared 21-metric schema,
plus four D'' cleaned variants held as sensitivity references. Exact provenance,
pinned download URLs, SHA-256 checksums and the measured data-quality findings
are in [`data/README.md`](data/README.md).

## 5. Dataset descriptions

See [`data/README.md`](data/README.md) §4 for measured characteristics and
[`reports/eda/phase3_eda_report.md`](reports/eda/phase3_eda_report.md) for the
full exploratory analysis.

## 6. Methodology

**The methodology is frozen.** Fifteen decisions govern the study. The first
seven, governing which population is studied and how it may be transformed, are
recorded in
[`reports/eda/phase3_methodology_freeze.md`](reports/eda/phase3_methodology_freeze.md),
mirrored as constants in [`src/sdp/policy.py`](src/sdp/policy.py), and asserted by
`tests/test_policy.py` - so changing one **breaks the build** rather than drifting
silently. Amending them requires the procedure at the end of the freeze document.

| # | Decision | Frozen as |
|---|---|---|
| 1 | Duplicate policy: dual-track (primary = all rows, sensitivity = exact duplicates removed) | `DUPLICATE_POLICIES` |
| 2 | Conflicting labels retained in both tracks | `assert_policy_invariants` |
| 3 | D'' variants are sensitivity references, not the primary population | `PRIMARY_DATASETS` |
| 4 | JM1's 5 incomplete rows retained; imputation is pipeline-internal | Phase 4 pipeline |
| 5 | PC1's 48 `loc = 0` rows retained and documented | freeze doc |
| 6 | No dataset-wide transformation; scaling is model-specific and fitted on training folds | Phase 4 pipeline |
| 7 | KC1/KC2 results always reported with their duplicate context | reporting rule |

Decisions 8-15 were frozen as later phases opened, each before the experiment
it governs was run. All fifteen live in the same register and the same
`DECISIONS` tuple:

| # | Decision | Phase |
|---|---|---|
| 8 | Decision-threshold policy (MCC-maximising, fitted on training data) | 5 |
| 9 | Statistical comparison protocol (paired cluster bootstrap, Holm-Bonferroni) | 5 |
| 10 | Class-imbalance handling | 6 |
| 11 | Hyperparameter tuning | 7 |
| 12 | Feature selection | 8 |
| 13 | Cross-project evaluation | 9 |
| 14 | Explainability | 10 |
| 15 | Global final model selection and final evaluation | 11 |

The protocol constants that govern every experiment are declared in one place,
[`src/sdp/config.py`](src/sdp/config.py):

| Constant | Value | Rationale |
|---|---|---|
| `RANDOM_SEED` | 42 | single seed threaded through every split, estimator and resampler |
| `TEST_SIZE` | 0.20 | stratified hold-out, untouched until final evaluation |
| `CV_N_SPLITS` | 5 | 10 folds would leave too few positives per fold on the smaller datasets |
| `PRIMARY_METRIC` | `average_precision` (PR-AUC) | accuracy is unusable under this level of imbalance |

## 7. Preprocessing

**Implemented (Phase 4).** The policy is fixed: every
parameter-learning step (imputation, scaling, resampling, feature selection) is
fitted **inside training folds only**, via `imblearn.pipeline.Pipeline`. The
duplicate policy is applied *before* the train/test split, identically to both
partitions, because it defines the population rather than transforming features.
See Decisions 1, 4 and 6 of the freeze.

## 8. Models

**Six candidate families** were carried through tuning, feature selection,
cross-project evaluation and final selection:

| Family | Role |
|---|---|
| Logistic regression | linear reference |
| Random forest | **selected globally (Decision 15)** |
| Gradient boosting | boosted-tree candidate |
| HistGradientBoosting | boosted-tree candidate |
| XGBoost | boosted-tree candidate |
| SVM | margin-based candidate |

A majority-class baseline is reported alongside them as the no-skill floor.
Phase 4 results: [`reports/phase4_modelling_report.md`](reports/phase4_modelling_report.md).

## 9. Imbalance handling

**Complete (Phase 6).** Compared `none` / `class_weight="balanced"` / random
oversampling / SMOTE / random undersampling, every one applied **inside**
cross-validation folds via `imblearn.pipeline.Pipeline`. The frozen final
configuration uses `balancing = none`; the comparison that justifies it is in
[`reports/phase6_balancing_analysis.md`](reports/phase6_balancing_analysis.md),
with the SMOTE feasibility audit in the same report.

## 10. Feature selection

**Complete (Phase 8).** The frozen final configuration uses
`all_21_features`; the 120-contrast comparison that justifies keeping the full
set is in [`reports/phase8_feature_selection.md`](reports/phase8_feature_selection.md).

## 11. Evaluation metrics

**Average precision (PR-AUC) is the primary metric**, reported with AP-lift
over each project's prevalence, because accuracy is uninformative at a
6.8-21.0% positive rate (measured: 6.76% PC1 to 20.95% KC2). Precision, recall, F1, MCC, balanced accuracy, specificity,
ROC-AUC, accuracy and the confusion matrix are all reported alongside it;
recall, F1, PR-AUC, MCC and balanced accuracy carry the interpretive weight.

Threshold-dependent metrics are measured at a threshold fitted on **training**
data under the MCC-maximising policy (Decision 8), never tuned on test data.

## 12. Experiments

**Complete through Phase 11.** Out-of-fold predictions are kept in separate,
non-overlapping directories so no phase can overwrite another's evidence:

| Directory | Contents | Files |
|---|---|---|
| [`experiments/oof/`](experiments/) | Phase 4-6 baseline and balancing runs | 340 |
| [`experiments/oof_tuned/`](experiments/) | Phase 7 tuned runs | 70 |
| [`experiments/oof_feature_selection/`](experiments/) | Phase 8 runs | 120 |
| [`experiments/oof_cross_project/`](experiments/) | Phase 9 transfer runs | 240 |
| [`experiments/explainability/`](experiments/) | Phase 10 SHAP arrays | 60 |
| [`experiments/final/`](experiments/final/) | Phase 11 selection, models, thresholds, results | 11 |

Per-phase analyses: Phases
[4](reports/phase4_modelling_report.md),
[5](reports/phase5_threshold_and_statistics_report.md),
[6](reports/phase6_balancing_analysis.md),
[7](reports/phase7_tuning_analysis.md),
[8](reports/phase8_feature_selection.md),
[9](reports/phase9_cross_project_analysis.md).

## 13. Results

The authoritative record is
[`experiments/final/final_test_results.csv`](experiments/final/) — the
**single** held-out evaluation, performed once after model selection had closed.
Read it together with
[`experiments/final/final_audit_manifest.json`](experiments/final/), which is
the post-test provenance record.

Global selection (pooled out-of-fold average precision, all five projects
pooled, 12,103 observations):

| Family | Pooled OOF AP |
|---|---|
| **random forest** | **0.4556** ← selected |
| XGBoost | 0.4312 |
| HistGradientBoosting | 0.4223 |
| Gradient boosting | 0.4198 |
| Logistic regression | 0.4105 |
| SVM | 0.3708 |

Per-project out-of-fold figures recorded beside these are **descriptive only**:
selection was made on the pooled value, so reading the per-project column as a
league table would be a different decision rule from the one the study
pre-registered.

Held-out test results are displayed by the application's Performance page
(§17) and are read from the frozen CSV, never recomputed.

## 14. Limitations

Three limitations are load-bearing for how these results may be used.

**1. The 21 metrics cannot be reproduced from source code.** Eleven of the 21
have exact documented definitions — cyclomatic, essential and design complexity
in NIST SP 500-235, and eight derived Halstead measures as formulas in Shepperd
et al. (2013). But the four Halstead base counts (`uniq_Op`, `uniq_Opnd`,
`total_Op`, `total_Opnd`) have **no documented counting rule** for C or C++ in
any authoritative source, including the metric vendor's own published glossary,
and all twelve Halstead features derive from those four. The original
generating tool is proprietary with no available source; the NASA source code
was never distributed with the datasets; and no published study validates an
independent extractor against the original metrics per module. The application
therefore accepts the 21 metrics directly and does **not** accept source code.

**2. The data has known quality problems.** The PROMISE copies of these
datasets carry substantially more referential-integrity violations than the
NASA MDP originals, and all four line-count metrics are exactly zero for a
sizeable share of modules — about a quarter of KC1 — while the code-line count
is populated. CM1's implementation language is not established anywhere in this
repository.

**3. Performance is modest and varies sharply by project.** AP-lift over
prevalence ranges from about 2.2x to 7.5x across the five projects, and CM1's
threshold-dependent metrics are close to the no-skill floor. These models rank
modules for attention; they do not reliably classify individual modules.

Ethical and practical limitations of acting on these predictions are in §17.6.

---

## 15. Reproducibility

### 15.1 Environment

Canonical, exactly-pinned environment (Python **3.12**):

```powershell
# Windows / PowerShell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt
pip install -e . --no-deps
```

```bash
# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
pip install -e . --no-deps
```

Loose (latest-compatible) install: `pip install -r requirements.txt`.
Conda alternative: `conda env create -f environment.yml`.

> **Why Python 3.12 and not the system 3.14?** Dependency *resolution* succeeds
> on 3.14, but binary wheel maturity for `xgboost`, `shap` and `numba`/`llvmlite`
> is better on 3.12. This is an engineering choice made to reduce the risk of a
> mid-study build failure; it has no bearing on the statistical methodology, but
> it is recorded because results are conditional on the environment.

> **Note on OneDrive.** This repository lives inside a OneDrive-synced folder.
> Sync can lock files while they are being written. If you see intermittent
> permission errors, exclude `.venv/` from sync or place the virtual environment
> outside the synced tree.

### 15.2 Verify the environment

```bash
python scripts/00_check_environment.py     # writes reports/environment.json
```

### 15.3 Pipeline commands

| Step | Command | Phase |
|---|---|---|
| Check environment | `python scripts/00_check_environment.py` | 1 ✅ |
| Download + freeze datasets | `python scripts/01_download_datasets.py` | 2 ✅ |
| Verify raw data checksums | `python scripts/01_download_datasets.py --verify-only` | 2 ✅ |
| Inspect datasets | `python scripts/02_inspect_datasets.py` | 2 ✅ |
| Exploratory data analysis | `python scripts/03_run_eda.py` | 3 ✅ |
| Build sensitivity-track data | `python scripts/03_build_derived_datasets.py` | 3 ✅ |
| Verify derived data checksums | `python scripts/03_build_derived_datasets.py --verify-only` | 3 ✅ |
| Baseline experiments | `python scripts/04_run_experiments.py` | 4 ✅ |
| Threshold + statistics | `python scripts/05_run_thresholded_experiments.py` | 5 ✅ |
| Imbalance experiments | `python scripts/06_run_balancing_experiments.py` | 6 ✅ |
| Hyperparameter tuning | `python scripts/07_run_tuning_experiments.py` | 7 ✅ |
| Feature selection | `python scripts/08_run_feature_selection.py` | 8 ✅ |
| Cross-project evaluation | `python scripts/09_run_cross_project.py` | 9 ✅ |
| Explainability | `python scripts/10_run_explainability.py` | 10 ✅ |
| Select + evaluate final model | `python scripts/11_select_and_evaluate_final.py` | 11 ✅ |
| Start API | `python -m uvicorn app.backend.main:app --reload --port 8000` | 12 ✅ |
| Start frontend | `cd app/frontend && npm run dev` | 13 ✅ |
| Run tests | `pytest -q` | 1 ✅ |

> **These experiment commands are recorded for provenance, not for re-running.**
> Phases 4-11 are complete and their outputs are frozen. `scripts/11` refuses
> to overwrite an existing Phase 11 artefact, and re-running an earlier phase
> would invalidate every result that depends on it. Run the pipeline only on a
> fresh clone with empty `experiments/` directories.
>
> Each numbered stage has a matching `*_statistical_analysis.py` that computes
> the comparisons from existing out-of-fold predictions without refitting; those
> are the safe commands to re-run.

## 16. API instructions

A FastAPI service that **serves the frozen Phase 11 models and nothing else**.
It loads fitted pipelines, reads thresholds from
[`experiments/final/`](experiments/final/), and predicts. It never calls
`fit`, `fit_transform` or `partial_fit`, never runs cross-validation or a
search, never reads a sealed test partition, and never writes into the research
tree. Those properties are asserted by `tests/test_app_backend.py` and
`tests/test_app_research_routes.py`, including a test that makes every fitting
method raise and then requires each endpoint to answer successfully.

### 16.1 Start it

```powershell
# from the repository root, with the virtual environment active
python -m uvicorn app.backend.main:app --reload --port 8000
```

All five random forests load during startup, which takes a few seconds; a
request issued while that is happening may time out. Interactive API
documentation is generated by FastAPI at **<http://127.0.0.1:8000/docs>**
(OpenAPI schema at `/openapi.json`).

### 16.2 Endpoints

| Method | Path | Returns |
|---|---|---|
| GET | `/api/health` | liveness, model family, dataset list, whether all models loaded |
| GET | `/api/model-info` | selected family, the 21-feature catalogue, per-project thresholds and hyperparameters, design fingerprint |
| POST | `/api/predict-metrics` | a score, threshold and decision for one supplied metric vector |
| GET | `/api/final-results` | the Phase 11 held-out evaluation, read from the frozen CSV |
| GET | `/api/global-selection` | the pooled out-of-fold comparison of the six families |
| GET | `/api/explainability/{dataset}` | Phase 10 global SHAP importance for one project |

The last three are **read-only reporting routes**. They live in
[`app/backend/research.py`](app/backend/), separate from the prediction code, so
that publishing a result cannot alter how a prediction is made. Their responses
carry `recomputed: false` and, for SHAP,
`computed_on: "training_partition"`.

### 16.3 Prediction request

```powershell
curl -X POST http://127.0.0.1:8000/api/predict-metrics `
  -H "Content-Type: application/json" `
  -d '{"dataset":"CM1","metrics":{"loc":39,"v(g)":7,"ev(g)":1,"iv(g)":5,
       "n":180,"v":930.59,"l":0.04,"d":25.45,"i":36.56,"e":23688.6,
       "b":0.31,"t":1316.03,"lOCode":38,"lOComment":4,"lOBlank":6,
       "lOCodeAndComment":1,"uniq_Op":14,"uniq_Opnd":22,"total_Op":100,
       "total_Opnd":80,"branchCount":13}}'
```

`dataset` must be one of `CM1`, `JM1`, `KC1`, `KC2`, `PC1`. `metrics` must
contain **exactly** the 21 canonical names, each a finite number. A request
that is merely close to that — one metric missing, a name misspelled, a string
or `NaN` where a number belongs — is refused with HTTP 422 naming the problem,
because otherwise it would reach the model and produce a confident-looking
number from the wrong inputs.

Error bodies carry a message and the offending field names. They do not carry
stack traces or filesystem paths; a server-side fault becomes a generic
message.

## 17. Frontend instructions

A React + Vite + TypeScript interface to the same frozen models. Full detail,
including the invariants its test suite enforces, is in
[`app/frontend/README.md`](app/frontend/README.md).

### 17.1 Install and start

```powershell
# terminal 1 — repository root
python -m uvicorn app.backend.main:app --reload --port 8000

# terminal 2 — app/frontend
cd app\frontend
npm install        # first time only
npm run dev
```

Then open **<http://localhost:5173>**.

> Use `localhost`, not `127.0.0.1`. Vite binds the hostname, which resolves to
> IPv6 on Windows; `http://127.0.0.1:5173` returns nothing.

The dev server proxies `/api/*` to `http://127.0.0.1:8000`, so no CORS
configuration is needed locally. To point the app at a backend elsewhere, copy
`app/frontend/.env.example` to `.env` and set `VITE_API_BASE_URL`.

### 17.2 Pages

| Route | What it shows | Where its numbers come from |
|---|---|---|
| `/` | service health, the five projects, the selected family | `/api/health`, `/api/model-info` |
| `/predict` | the 21-metric form and its result | `/api/predict-metrics` |
| `/performance` | the held-out evaluation and global selection | `/api/final-results`, `/api/global-selection` |
| `/explainability` | Phase 10 global SHAP importance per project | `/api/explainability/{dataset}` |
| `/methodology` | datasets, metrics, protocol, limitations | static prose + `/api/model-info` |

### 17.3 Using the 21-metric interface

1. Choose the project whose model should score the module. Each project has its
   own fitted pipeline and its own threshold, so this is a required choice —
   scoring CM1 metrics against the JM1 model is a category error.
2. Enter all 21 metrics. They are grouped into McCabe complexity, Halstead base
   counts, Halstead derived measures, and line counts. Each field carries the
   research package's own description, and an info button gives the defining
   formula where one exists.
3. **Load synthetic example** fills the form with an invented, internally
   consistent vector — it satisfies `n = total_Op + total_Opnd`,
   `v = n·log₂(uniq_Op + uniq_Opnd)`, `d = (uniq_Op/2)(total_Opnd/uniq_Opnd)`,
   `l = 1/d`, `i = v/d`, `e = v·d`, `b = v/3000`, `t = e/18` and
   `branchCount = 2·v(g) − 1`. It is **not** a row from any dataset, training
   or test, and the page says so whenever it is used.
4. **Predict** posts the vector and displays the score, threshold, margin and
   decision returned by the backend.

### 17.4 Reading the output: score, threshold, probability

These three are **not** the same thing, and conflating them is the most likely
misreading of this application.

- **Score** is the random forest's positive-class output: the fraction of trees
  voting "defective", read via `predict_proba` and indexed by `classes_`. It is
  a ranking quantity.
- **Threshold** is the per-project cut fitted on **training** data under the
  MCC-maximising policy (Decision 8). The decision rule is exactly
  `score >= threshold`, never a default of 0.5. Because defects are a 6.8-21.0%
  minority, the fitted thresholds sit between roughly 0.26 and 0.55, so a score
  of 0.3 can mean "flag this" in one project and "do not" in another.
- **Probability** is what the score is *not*. The model was never calibrated,
  and no calibration curve was fitted or reported in this study. A score of
  0.45 does not license the statement "this module has a 45% chance of being
  defective". Treat the score as a position in a ranking, not a probability.

### 17.5 A demonstration prediction is not an experimental result

| | Demonstration prediction | Experimental result |
|---|---|---|
| Where | `/predict` | `/performance` |
| Input | metrics you typed | sealed test partitions |
| When computed | on request | once, by Phase 11, then closed |
| What it supports | that the software works | the study's claims |

A prediction on user-supplied metrics is a model output for those inputs. It is
not evidence about any real module, it is not a held-out test result, and it
must not be quoted as a performance figure. The application states this on the
prediction page itself.

Nothing you enter is stored. The only thing kept in the browser is the
light/dark theme preference.

### 17.6 Why source-code upload is not supported

Because exact compatibility with the historical NASA/PROMISE metric definitions
has not been established — see §14, limitation 1. The 21-metric interface is
the research-grade route precisely because its inputs are the quantities the
models were trained on. A parser that produced *plausible* metrics would be
feeding the models different quantities under the same names, with no way to
bound the difference. `app/backend/metrics/` is reserved for such an extractor
and is deliberately empty.

**Ethical and practical limitations of acting on these predictions.** A flagged
module is a suggestion about where to look, derived from five NASA systems
written in C and C++ in the 1990s. Four cautions follow. Performance is modest
(§14, limitation 3), so false positives and false negatives are both common.
Transfer to a different codebase, language or era is unevidenced; the
cross-project results (Phase 9) are the relevant evidence and they are not
encouraging. These metrics measure size and control-flow shape, so a model
built on them will tend to flag large, complex modules — which may simply be
the modules that do the most work. And defect-prediction output must never be
used to appraise or rank the people who wrote the code: the unit of analysis is
a module, the label is a historical fault record of uncertain completeness, and
nothing in this study supports an inference about individual performance.

### 17.7 Testing and troubleshooting

```powershell
# Python: backend + research routes + the full research suite
pytest -q                                      # whole suite
pytest -q tests/test_app_backend.py tests/test_app_research_routes.py

# Frontend
cd app\frontend
npm test            # Vitest, once
npx tsc --noEmit    # type-check
npm run build       # type-check + production build
```

| Symptom | Cause and fix |
|---|---|
| `http://127.0.0.1:5173` returns nothing | Vite binds `localhost`; use <http://localhost:5173> |
| First request after starting the API times out | the five forests are still loading; retry |
| 503 with "not found" naming an artefact | `experiments/final/` is incomplete — the API refuses to serve a model it cannot load rather than guessing |
| 422 on a prediction | the metric object is not exactly the 21 canonical names as finite numbers; the message names the offending fields |
| Frontend shows "Backend unavailable" | the API is not running on port 8000, or `VITE_API_BASE_URL` points elsewhere |
| `npm run dev` fails on port 5173 | another process holds the port; stop it or pass `--port` |

## 18. Repository layout

```
.
├── data/
│   ├── raw/          # immutable source datasets + SHA-256 manifest (committed)
│   ├── interim/      # derived, regenerable data (git-ignored)
│   │   └── sensitivity_dedup/   # Decision 1 sensitivity track + PROVENANCE.json
│   └── processed/    # regenerable model-ready data (git-ignored)
├── src/sdp/          # importable research package
│   └── policy.py     # the frozen methodology, in code
├── scripts/          # numbered, runnable pipeline stages (00-11)
├── app/                     # the application layer — consumes the research,
│   ├── backend/             #   never produces it
│   │   ├── config.py        # reads the frozen artefacts; hard-codes nothing
│   │   ├── schemas.py       # the 21-metric request contract
│   │   ├── predictor.py     # loads fitted pipelines; predicts only
│   │   ├── research.py      # read-only reporting routes
│   │   ├── main.py          # FastAPI app
│   │   └── metrics/         # reserved for a metric extractor; empty by design
│   └── frontend/            # React + Vite + TypeScript
│       └── src/{lib,components,pages,test}/
├── experiments/
│   ├── results/      # model_results.csv — the evidential record (committed)
│   ├── oof*/         # out-of-fold predictions, one directory per phase
│   ├── explainability/      # Phase 10 SHAP arrays (.npz)
│   └── final/        # Phase 11: selection, fitted models, thresholds, results
├── reports/
│   ├── figures/      # generated figures (git-ignored, regenerable)
│   ├── tables/       # evidence tables behind every reported number
│   ├── eda/          # Phase 3 reports + the METHODOLOGY FREEZE
│   ├── logs/         # run logs (audit trail)
│   └── research_report.md
├── models/           # serialised artefacts (joblib)
├── tests/
├── requirements.txt        # direct dependencies
├── requirements.lock.txt   # exact pinned closure
└── environment.yml         # conda alternative
```

## 19. Citation and acknowledgement

No citation is listed in this repository until the corresponding source has been
verified, in line with the project's rule against fabricated references.

### 19.1 Verified sources

The following were retrieved and read in full, and are the basis for the metric
definitions and data-quality statements in §14:

- A. H. Watson and T. J. McCabe, *Structured Testing: A Testing Methodology
  Using the Cyclomatic Complexity Metric*, NIST Special Publication 500-235,
  September 1996. The authoritative algorithmic definitions of cyclomatic
  complexity `v(G)`, essential complexity `ev(G)` (§10.2) and module design
  complexity `iv(G)` with its five design-reduction rules (§7.3, Fig. 7-2).
  Also the source of the invariant that `ev(G)` can never equal 2, which this
  project used as a conformance check on the datasets.
- M. Shepperd, Q. Song, Z. Sun and C. Mair, "Data Quality: Some Comments on the
  NASA Software Defect Datasets", *IEEE Transactions on Software Engineering*,
  39(9):1208-1215, September 2013. The source of the 18 referential-integrity
  checks, including the eight derived Halstead formulas, and of the comparison
  showing that the PROMISE and NASA MDP copies of these datasets differ.
- McCabe Software, *McCabe IQ metrics glossary*
  (<https://www.mccabe.com/iq_research_metrics.htm>). Cited for what it does
  **not** define: the line-count metrics, the Halstead operator/operand
  counting rules, and branch count.

Dataset provenance, pinned download URLs and SHA-256 checksums are in
[`data/README.md`](data/README.md).

### 19.2 Claims still requiring source verification

- **CM1's implementation language.** Widely reported in the secondary
  literature as C, but not stated in this repository's copy of the dataset and
  not confirmed against a NASA primary source. Treated as unestablished
  throughout.
- Three papers relevant to §14 were identified but could not be retrieved in
  full (D. Gray et al., EASE 2011 and IET Software 2012; J. Petrić et al.,
  PROMISE 2016). They are cited nowhere in this repository's claims; anything
  resting on them is marked as requiring verification.

### 19.3 Acknowledgement

The datasets originate with the NASA Metrics Data Program and were obtained
through the PROMISE software engineering repository.

## 20. Licence

MIT (code). Dataset licensing and redistribution terms are recorded in
`data/README.md` in Phase 2.
