# Predicting Software Defects Using Machine Learning and Repository-Based Software Metrics

### A Cross-Dataset Empirical Study

> **Project status: Phases 1-3 of 15 complete. Methodology FROZEN 2026-09-05.**
> Datasets acquired and frozen (Phase 2); exploratory analysis complete (Phase 3);
> the seven methodological decisions governing Phase 4 onward are recorded in
> [`reports/eda/phase3_methodology_freeze.md`](reports/eda/phase3_methodology_freeze.md)
> and enforced by `tests/test_policy.py`.
> **No model has been trained and no result is reported anywhere in this
> repository.** Sections below marked *PENDING* are structural placeholders.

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

**The methodology is frozen.** The seven decisions governing which population is
studied and how it may be transformed are recorded in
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

The protocol constants that govern every experiment are declared in one place,
[`src/sdp/config.py`](src/sdp/config.py):

| Constant | Value | Rationale |
|---|---|---|
| `RANDOM_SEED` | 42 | single seed threaded through every split, estimator and resampler |
| `TEST_SIZE` | 0.20 | stratified hold-out, untouched until final evaluation |
| `CV_N_SPLITS` | 5 | 10 folds would leave too few positives per fold on the smaller datasets |
| `PRIMARY_METRIC` | `average_precision` (PR-AUC) | accuracy is unusable under this level of imbalance |

## 7. Preprocessing

*Implementation PENDING — Phase 4.* The policy is already fixed: every
parameter-learning step (imputation, scaling, resampling, feature selection) is
fitted **inside training folds only**, via `imblearn.pipeline.Pipeline`. The
duplicate policy is applied *before* the train/test split, identically to both
partitions, because it defines the population rather than transforming features.
See Decisions 1, 4 and 6 of the freeze.

## 8. Models

*PENDING — Phase 5 onwards.* Planned: Majority-class baseline, Logistic
Regression, Decision Tree, Random Forest, Gradient Boosting, HistGradientBoosting,
XGBoost, SVM, k-NN.

## 9. Imbalance handling

*PENDING — Phase 6.* Planned comparison: none / `class_weight="balanced"` /
random oversampling / SMOTE / random undersampling — all applied **inside**
cross-validation folds via `imblearn.pipeline.Pipeline`.

## 10. Feature selection

*PENDING — Phase 8.*

## 11. Evaluation metrics

*PENDING — full discussion in the research report.* Accuracy, precision, recall,
F1, ROC-AUC, PR-AUC (average precision), specificity, balanced accuracy, MCC and
the confusion matrix will all be reported; recall, F1, PR-AUC, MCC and balanced
accuracy carry the interpretive weight.

## 12. Experiments

*PENDING.* Results accumulate in
[`experiments/results/model_results.csv`](experiments/results/).

## 13. Results

*PENDING — this section will remain empty until experiments have been executed.*

## 14. Limitations

*PENDING — Phase 15.*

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
| Run preprocessing | *PENDING* | 4 |
| Baseline models | *PENDING* | 5 |
| Imbalance experiments | *PENDING* | 6 |
| Hyperparameter tuning | *PENDING* | 7 |
| Feature selection | *PENDING* | 8 |
| Cross-project evaluation | *PENDING* | 9 |
| Explainability | *PENDING* | 10 |
| Train + save final model | *PENDING* | 11 |
| Start API | *PENDING* | 12 |
| Start frontend | *PENDING* | 13 |
| Run tests | `pytest -q` | 1 ✅ |

## 16. API instructions

*PENDING — Phase 12 (FastAPI).*

## 17. Frontend instructions

*PENDING — Phase 13 (React).*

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
├── scripts/          # numbered, runnable pipeline stages
├── experiments/
│   └── results/      # model_results.csv — the evidential record (committed)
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

*PENDING — Phase 2 will record the exact dataset provenance and the citations
owed to the NASA Metrics Data Program, the PROMISE repository, and the
data-quality analyses of these datasets in the literature.*

No citation is listed in this repository until the corresponding source has been
verified, in line with the project's rule against fabricated references.

## 20. Licence

MIT (code). Dataset licensing and redistribution terms are recorded in
`data/README.md` in Phase 2.
