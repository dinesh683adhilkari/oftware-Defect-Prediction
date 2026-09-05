# Predicting Software Defects Using Machine Learning and Repository-Based Software Metrics

### A Cross-Dataset Empirical Study

> **Project status: Phase 1 of 15 complete (repository and environment setup).**
> No experiments have been run yet. **No results are reported anywhere in this
> repository, and none will be written until the corresponding code has actually
> executed.** Sections below marked *PENDING* are structural placeholders.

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

*PENDING — populated in Phase 2.* Target datasets: **CM1, JM1, KC1, KC2, PC1**
(NASA MDP, distributed via the PROMISE repository). Exact provenance, download
URLs, SHA-256 checksums, and a discussion of the known data-quality problems in
these datasets will be recorded in [`data/README.md`](data/README.md) once the
files have actually been obtained and inspected.

## 5. Dataset descriptions

*PENDING — Phase 2/3.*

## 6. Methodology

*PENDING — Phase 4 onwards.* The protocol constants that govern every
experiment are declared in one place, [`src/sdp/config.py`](src/sdp/config.py):

| Constant | Value | Rationale |
|---|---|---|
| `RANDOM_SEED` | 42 | single seed threaded through every split, estimator and resampler |
| `TEST_SIZE` | 0.20 | stratified hold-out, untouched until final evaluation |
| `CV_N_SPLITS` | 5 | 10 folds would leave too few positives per fold on the smaller datasets |
| `PRIMARY_METRIC` | `average_precision` (PR-AUC) | accuracy is unusable under this level of imbalance |

## 7. Preprocessing

*PENDING — Phase 4.*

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
| Download / prepare datasets | *PENDING* | 2 |
| Exploratory data analysis | *PENDING* | 3 |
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
│   ├── interim/      # scratch space between stages (git-ignored)
│   └── processed/    # regenerable model-ready data (git-ignored)
├── src/sdp/          # importable research package
├── scripts/          # numbered, runnable pipeline stages
├── experiments/
│   └── results/      # model_results.csv — the evidential record (committed)
├── reports/
│   ├── figures/      # generated figures (git-ignored, regenerable)
│   ├── tables/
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
