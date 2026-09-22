# Phase 7 Methodology Freeze — Hyperparameter Tuning

**Status: FROZEN, pending approval to run the grid.**

| | |
|---|---|
| **Decision** | 11 — Hyperparameter tuning |
| **Frozen on** | 2026-09-22 |
| **Approved by** | Researcher (project supervisor of record) |
| **Evidence base** | [`phase6_balancing_analysis.md`](../phase6_balancing_analysis.md), [`phase5_threshold_and_statistics_report.md`](../phase5_threshold_and_statistics_report.md) |
| **Machine-readable form** | [`src/sdp/policy.py`](../../src/sdp/policy.py) (`DECISIONS[11]`, `PHASE7_CANDIDATES`), [`src/sdp/tuning.py`](../../src/sdp/tuning.py) (`SEARCH_SPACES`) |
| **Enforced by** | [`tests/test_phase7_tuning.py`](../../tests/test_phase7_tuning.py) |
| **Search-space fingerprint** | `00f3574d994d40ea…` (SHA-256, stored in the run manifest) |

As in Phases 3 and 6, this decision is recorded three times — here in prose, in
`sdp.policy` as constants, and in the test suite as assertions — so that the
written protocol and the executed protocol cannot drift apart silently.

---

## 1. What Phase 7 asks

RQ4: **does hyperparameter tuning improve discrimination beyond the default
configurations used in Phases 4–6?**

Every result so far is a statement about *library defaults*. That is a real
limitation: a reader is entitled to ask whether the models were simply
under-configured, and whether Phase 6's finding that balancing does not help
would survive tuning. Phase 7 answers the first question directly and bounds the
second.

The primary metric remains **average precision**. ROC-AUC, MCC, F1, precision,
recall, specificity and the five threshold-policy operating metrics are recorded
and may be reported, but no selection is ever made on them.

---

## 2. Relationship to Decision 10

Decision 10 lists "hyperparameter tuning, feature selection, feature
engineering, cross-project validation, SHAP, or final test evaluation" among the
things Phase 6 forbids. Decision 11 lifts **only** the first of those, **only**
for Phase 7, and only under the protocol below. Feature selection, feature
engineering, cross-project validation, SHAP and test evaluation remain forbidden
and are untouched by this freeze.

Nothing in Phases 1–6 is re-run, re-fitted or modified. Phase 7 reads the Phase
5/6 out-of-fold artefacts and writes nothing into them.

---

## 3. The nested structure

For each of the five **outer** folds of each cell:

1. Partition the outer *training* rows into five **inner** folds
   (`StratifiedKFold(5, shuffle=True, random_state=43)`).
2. Fit every pre-declared candidate configuration on each inner training split
   and score the held-out inner split.
3. Select the configuration with the highest **mean inner-fold average
   precision**. Ties break to the earliest candidate — a stated rule, not an
   accident of ordering.
4. Select the five frozen thresholds from the **winning configuration's inner
   out-of-fold scores**, exactly as Phase 5 selected them from the default
   configuration's.
5. Refit the winner on the whole outer training fold and score the outer
   validation fold **once**.

The outer validation fold is touched exactly once, at step 5. It contributes
nothing to the configuration and nothing to the threshold.

**What the outer score therefore estimates.** Because the configuration is
chosen inside the fold and scored outside it, the tuned AP estimates the
performance of the **tuning procedure**, not of any one configuration. That is
what a practitioner running this search on their own data would obtain, and it
is the only quantity these folds can support. A single configuration chosen on
all the data and then scored on the same data would be a different — and
optimistically biased — number.

### Why hyperparameters are per fold and never collapsed

Each outer fold keeps its own selection. Collapsing the five into one global
choice would mean selecting it with data that also produces the reported score,
which is precisely the bias the nesting exists to remove. The variation between
folds is not noise to be averaged away: it is the **measured stability of the
tuning procedure**, and a procedure that picks a different configuration in
every fold is evidence that the inner folds cannot resolve the space. That
stability is reported in `phase7_selected_hyperparameters.csv` and in the
hyperparameter-stability figure.

### Why the search objective is threshold-free

Optimising a thresholded metric would make the configuration depend on the
cutoff, collapsing "tune the model" and "tune the threshold" into one operation
and undoing Decision 8's deliberate separation of them. Thresholds are selected
*after* the configuration, never jointly, and are **never tuned as
hyperparameters**. Thresholds are never averaged across folds; each fold's
threshold is applied to that fold's own validation rows and the resulting
per-fold metrics are averaged instead.

**One residual bias, stated rather than hidden.** The threshold is selected from
the *winning* configuration's inner scores, and those scores carry the winner's
curse from step 3. This affects threshold-dependent metrics only. It cannot
affect average precision, which is threshold-free and is the primary estimand.
The per-fold gap between inner and outer AP is recorded as
`inner_minus_outer_ap` so the size of that optimism is visible rather than
assumed.

---

## 4. The candidate matrix

Seven model × balancing candidates × 5 datasets × 2 duplicate policies =
**70 cells**.

| # | Model | Balancing | Role | Why it is here |
|---|---|---|---|---|
| 1 | `random_forest` | `none` | confirmatory | Strongest default ranker on JM1; Phase 6 gave five of its six Holm survivors against a *balanced* random forest, so it is tuned unbalanced |
| 2 | `hist_gradient_boosting` | `none` | confirmatory | Best mean ΔAP of any model in Phase 6 and the most responsive to configuration |
| 3 | `logistic_regression` | `none` | confirmatory | Interpretable linear reference; regularisation is the one lever likely to matter on 21 collinear metrics |
| 4 | `gradient_boosting` | `none` | confirmatory | Represents classic boosting alongside the histogram variants |
| 5 | `xgboost` | `none` | confirmatory | The most widely tuned estimator in this literature; omitting it would make a negative result easy to dismiss |
| 6 | `svm` | `none` | confirmatory | The only `decision_function` model, and the one whose defaults are least likely to suit these features |
| 7 | `hist_gradient_boosting` | `smote` | **exploratory** | Phase 6's only positive model × strategy signal — and Holm-significant nowhere |

**Why `none` is the balancing strategy throughout the confirmatory set.**
Phase 6 ran 250 paired contrasts. Six survived Holm; **all six favoured
`none`**, and **zero** favoured any balancing strategy. `class_weight`
(mean ΔAP −0.0076) and `random_oversample` (−0.0061) were each beaten
significantly and never won. Admitting them to Phase 7 would require a
pre-declared reason that the Phase 6 evidence does not supply, so they are
excluded.

**Why HGB + SMOTE is exploratory and not confirmatory.** Phase 6 measured a mean
ΔAP of +0.0107 for this combination and 7 of 10 cells positive — but it survived
Holm in no family, and it was the **post-hoc best of 25 model × strategy
combinations**, which is exactly the condition under which a spurious maximum
appears. Independently, the SMOTE feasibility audit found **86.72%** of synthetic
observations fractional in strictly-integer metrics, **98.62%** fractional in
count metrics, and **3.66%** violating the Halstead length identity (against a
real-minority baseline of 0.00%, 0.00% and 2.14%). It is carried to be tested,
not believed, and it is reported outside the confirmatory family.

**Models deliberately excluded.** `majority` (a tuned baseline is not a
baseline), `decision_tree` and `knn` (no positive Phase 6 signal that would
justify the fits).

---

## 5. The search spaces

Bounded and pre-declared in `sdp.tuning.SEARCH_SPACES`. Small spaces are
enumerated exhaustively (`grid`); larger ones are sampled **without replacement**
from the full product by a generator seeded only with 42 (`random`), so the
candidate list is a pure function of (model, seed).

The spaces are deliberately small. A larger space buys a higher *inner* score
and a worse *outer* one: the winner's curse grows with the number of candidates
while the data available to resolve them does not.

| Model | Parameters and values | Mode | Full space | Evaluated |
|---|---|---|---|---|
| `random_forest` | `n_estimators` (300, 600); `max_depth` (None, 8, 16); `min_samples_leaf` (1, 2, 5); `max_features` ("sqrt", 0.3) | random | 36 | **12** |
| `hist_gradient_boosting` | `learning_rate` (0.03, 0.06, 0.1, 0.2); `max_leaf_nodes` (15, 31, 63); `min_samples_leaf` (10, 20, 40); `l2_regularization` (0.0, 1.0); `max_iter` (200, 400) | random | 144 | **12** |
| `logistic_regression` | `C` (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30) | grid | 8 | **8** |
| `gradient_boosting` | `n_estimators` (100, 200, 300); `learning_rate` (0.05, 0.1, 0.2); `max_depth` (2, 3, 5); `subsample` (0.8, 1.0) | random | 54 | **10** |
| `xgboost` | `n_estimators` (300, 600); `learning_rate` (0.03, 0.1, 0.3); `max_depth` (3, 6, 9); `subsample` (0.8, 1.0); `colsample_bytree` (0.8, 1.0); `min_child_weight` (1, 5) | random | 144 | **12** |
| `svm` | `C` (0.1, 1, 10, 100); `gamma` ("scale", 0.01, 0.1) | grid | 12 | **12** |

**The SVM kernel is fixed at `rbf`** so the score stays on the
`decision_function` scale Phase 5 froze for this model. A search value that
changed the score scale would make Phase 7 thresholds incomparable with Phase
5's; this is asserted by a test.

**No search parameter touches the feature set.** `max_features` selects how many
features each split considers inside a forest; it is not feature selection, and
all 21 features remain available to every model in every fold.

### Fit budget

| Model | Candidates | Inner fits/cell | Refits/cell | Fits/cell | Cells | Total |
|---|---:|---:|---:|---:|---:|---:|
| `random_forest` | 12 | 300 | 5 | 305 | 10 | 3,050 |
| `hist_gradient_boosting` (none) | 12 | 300 | 5 | 305 | 10 | 3,050 |
| `logistic_regression` | 8 | 200 | 5 | 205 | 10 | 2,050 |
| `gradient_boosting` | 10 | 250 | 5 | 255 | 10 | 2,550 |
| `xgboost` | 12 | 300 | 5 | 305 | 10 | 3,050 |
| `svm` | 12 | 300 | 5 | 305 | 10 | 3,050 |
| `hist_gradient_boosting` (smote) | 12 | 300 | 5 | 305 | 10 | 3,050 |
| **Total** | | | | | **70** | **19,850** |

Inner fits per cell = candidates × 5 inner folds × 5 outer folds.
Projected wall-clock, measured from per-fit timings on JM1 and scaled by
training-set size (quadratically for the SVM, linearly otherwise):
**approximately 1.2 hours**, single process. JM1 accounts for roughly 77% of it.

---

## 6. The comparison and its multiplicity family

**Primary estimand:** ΔAP = AP(tuned) − AP(default), **paired on identical
out-of-fold observations**. The default arm is the existing Phase 5/6 artefact
for the same dataset, policy, model and balancing strategy. Both phases generate
their outer folds from the same seeded splitter over the same split, so row
indices, labels and fold assignments align exactly — verified in preflight and
asserted before every contrast is computed.

**Secondary estimand:** ΔAP-lift = ΔAP / prevalence. Within a cell the
out-of-fold rows are identical across the two arms, so prevalence is constant
and ΔAP-lift = ΔAP / prevalence *exactly*. The lift interval is the AP interval
rescaled — a change of units, not independent evidence.

**Inference.** Paired bootstrap on the out-of-fold predictions, 2000 resamples,
95% percentile intervals, seed 42. The **cluster bootstrap** over
feature-identical groups is the primary interval; the module-level bootstrap is
secondary. Fold averages are never compared with a t-test.

**Confirmatory family:** dataset × duplicate_policy — **10 families of 6**.
Holm–Bonferroni within each family, **m = 6**.

**The exploratory candidate is not in the family.** It receives no Holm-adjusted
*p*-value, and its raw result is reported separately and labelled exploratory.
Including it would inflate every confirmatory *p*-value by 7/6 on the strength
of a comparison declared non-confirmatory before the grid ran; promoting it
after seeing Phase 7 results would be the after-the-fact family change Decision
9 forbids.

**Not used:** BH-FDR (explicitly not approved in Phase 6). Practical-significance
cutoffs (`PRACTICAL_SIGNIFICANCE_THRESHOLD` remains `None`; no literature value
was found in Phase 5 and one was not invented).

---

## 7. Data and leakage rules

1. Five datasets: CM1, JM1, KC1, KC2, PC1.
2. Two duplicate policies: `primary_all_rows`, `sensitivity_exact_dedup`.
3. All 21 frozen features. No feature engineering. No feature selection.
4. No cross-project validation. No SHAP. **No test evaluation.**
5. Test rows never enter hyperparameter selection — the tuner is handed
   `split.X_train` and never sees the test partition.
6. Hyperparameters are selected strictly inside each outer training fold.
7. Outer validation rows are excluded from every inner fold.
8. Threshold selection is nested and downstream of the configuration choice.
9. Seed 42 throughout.
10. Balancing, where used, stays inside `imblearn.pipeline.Pipeline` and applies
    during `fit` only — unchanged from Decision 10.

### Artefact isolation

Phase 7 writes tuned out-of-fold scores to **`experiments/oof_tuned/`**, a
separate directory reached by a separate function (`tuned_oof_path` /
`write_tuned_oof`). Filenames intentionally coincide with the untuned ones.

This is a directory separation rather than a filename suffix on purpose. Phase 6
lost two Phase 5 artefacts to a filename collision, and a third to a test that
deleted what it had written; a suffix convention only protects what someone
remembered to suffix. `write_tuned_oof` additionally refuses any path resolving
under `experiments/oof/`, and the runner compares the untuned file listing
before and after the grid and aborts if it changed.

---

## 8. Outputs

| Artefact | Contents |
|---|---|
| `experiments/results/phase7_results.csv` | One row per cell × threshold policy (350 rows) |
| `experiments/results/phase7_fold_details.csv` | One row per cell × outer fold (350 rows): selected configuration, inner AP, outer AP, thresholds, positive rates |
| `experiments/results/phase7_candidate_scoreboard.csv` | One row per cell × fold × candidate (3,900 rows): every configuration's inner AP |
| `experiments/oof_tuned/*.csv` | 70 tuned out-of-fold prediction files |
| `reports/tables/phase7_tuning_results.csv` | AP tuned vs default, ΔAP, ΔAP-lift per cell |
| `reports/tables/phase7_selected_hyperparameters.csv` | Per-cell fold agreement, modal configuration, stability |
| `reports/tables/phase7_statistical_comparisons.csv` | The 70 paired contrasts with intervals and Holm-adjusted *p* |
| `reports/tables/phase7_model_summary.csv` | Per candidate |
| `reports/tables/phase7_dataset_summary.csv` | Per dataset × policy |
| `reports/tables/phase7_sensitivity_summary.csv` | Primary vs sensitivity, per cell |
| `reports/figures/phase7_*.png` | Five figures (see §9) |
| `reports/phase7_tuning_analysis.md` | The Phase 7 report |

---

## 9. Figures

| File | Shows |
|---|---|
| `phase7_tuned_vs_untuned.png` | Tuned AP against default AP, one point per cell |
| `phase7_delta_ap_intervals.png` | Forest plot of all 70 contrasts with cluster intervals, both tracks |
| `phase7_model_effects.png` | ΔAP distribution by candidate |
| `phase7_primary_vs_sensitivity.png` | ΔAP in one duplicate-policy track against the other |
| `phase7_hyperparameter_stability.png` | Fold agreement on the selected configuration |

---

## 10. What this decision forbids

1. Selecting hyperparameters using outer validation performance.
2. Including outer validation rows in any inner search fold.
3. Tuning the decision threshold as a hyperparameter.
4. Optimising the search on a threshold-dependent metric.
5. Averaging thresholds across outer folds.
6. Collapsing per-fold hyperparameters into one global choice and reporting the
   outer folds as if they had validated it.
7. Adding a model, balancing strategy or search-space value after seeing results.
8. Promoting the exploratory candidate into the confirmatory family.
9. Applying BH-FDR or any correction other than per-family Holm.
10. Introducing a practical-significance cutoff.
11. Overwriting any Phase 5 or Phase 6 out-of-fold artefact.
12. Feature selection, feature engineering, cross-project validation, SHAP, or
    final test evaluation.

---

## 11. Preflight verification

Completed before any request to run the grid:

| Check | Result |
|---|---|
| Search spaces enumerate/sample as declared, no duplicate candidates | 6 spaces verified |
| Candidate list is a pure function of (model, seed) | verified for all six |
| Fit budget | 19,850 fits across 70 cells |
| Runtime projection | ~1.2 h, from measured per-fit timings |
| Smoke test: one real cell end to end | CM1 / primary / `logistic_regression`, 205 fits, 8.2 s |
| Tuned and untuned out-of-fold frames pair exactly | `row_index`, `y_true`, `outer_fold` identical |
| Per-fold selection genuinely varies | 2 distinct configurations across 5 folds |
| Re-running a fold reproduces its selection | identical winner, config and scores |
| Phase 5/6 artefacts | 340 files, unchanged |
| Test-set metrics generated | none |
| Integrity tests | 26 passed |
