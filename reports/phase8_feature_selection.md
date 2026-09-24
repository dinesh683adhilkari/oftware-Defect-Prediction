# Phase 8 — Feature Selection: Methodology (Decision 12)

**Status: FROZEN, pending approval to run the grid. No Phase 8 experiment has
been executed, and this document contains no empirical findings.**

| | |
|---|---|
| **Decision** | 12 — Feature selection |
| **Research question** | RQ6 — does feature selection improve predictive performance and/or reduce model complexity? |
| **Frozen on** | 2026-09-23 |
| **Machine-readable form** | [`src/sdp/policy.py`](../src/sdp/policy.py) (`DECISIONS[12]`, `FEATURE_CONFIGS`), [`src/sdp/feature_selection.py`](../src/sdp/feature_selection.py) |
| **Enforced by** | [`tests/test_phase8_feature_selection.py`](../tests/test_phase8_feature_selection.py) |
| **Design fingerprint** | `0e896ed15af439d3…` (SHA-256, stored in the run manifest) |

---

## 1. RQ6 and the primary estimand

**ΔAP = AP(feature-selected model) − AP(all-21-feature baseline)**, paired on
**identical outer-validation observations**.

Average precision remains the primary metric. ROC-AUC, MCC, F1, precision,
recall, specificity, selected-feature count, selection frequency and fit time
are recorded as secondary outcomes. No selection is made on accuracy, and **no
final model selection happens in Phase 8** — that is Phase 10's question.

---

## 2. Decision 12 in full

Phase 8 evaluates exactly three feature configurations —
`all_21_features` (no selector), `mi_top_15` and `mi_top_10` — against the six
Phase 7 **confirmatory** models, all with `balancing=none`, across five datasets
and both duplicate policies: **5 × 2 × 6 × 3 = 180 cells**.

The selector is a single pre-declared, model-independent filter:
`SelectKBest(mutual_info_classif)` with `discrete_features=False`,
`n_neighbors=3`, `random_state=42`, placed **inside the pipeline** immediately
after median imputation and **before** robust scaling.

The feature configuration is a **fixed experimental arm**, not a tuned choice.
Within each arm the Phase 7 hyperparameter search is re-run independently per
outer fold. Per-fold hyperparameters and per-fold feature sets are **never**
collapsed into a global choice.

Seed 42 throughout. The 21 canonical features are the only feature source.
Phase 4–7 artefacts are never modified. **No Phase 8 result evaluates the
sealed test set.**

---

## 3. Why this selector

| Alternative | Why not |
|---|---|
| Wrapper (RFE, sequential selection) | Selects features using the very estimator whose performance is then reported, so the reported score is optimistic in a way the outer fold cannot remove |
| Embedded importance (tree gain, L1 path) | Makes the selection model-dependent, so `mi_top_10` would mean a different ten features for a forest than for an SVM and the six models would no longer be comparable |
| Pearson / Spearman filter | Phase 3 found these distributions heavily skewed with several non-monotone relationships; a correlation filter cannot see those |
| **Mutual information filter** | **Model-independent, non-parametric, makes no monotonicity or distributional assumption, and gives every model the identical feature set in every fold** |

Because six models are compared inside each arm, the selector has to be
model-independent or the arms stop meaning the same thing across models. That
requirement is what eliminates the wrapper and embedded options, not their
general quality.

### Candidate K values

| Config | K | Status |
|---|---:|---|
| `all_21_features` | 21 | Baseline; no selector inserted |
| `mi_top_15` | 15 | Moderate reduction (−29%) |
| `mi_top_10` | 10 | Aggressive reduction (−52%) |
| `mi_top_5` | 5 | **Considered and excluded** — see below |

`mi_top_5` was examined during design and deliberately **not** admitted. Phase 3
showed the seven Halstead quantities (`v`, `l`, `d`, `i`, `e`, `b`, `t`) are
deterministic functions of the base counts, so the effective dimensionality is
well below 21 and an aggressive K is defensible in principle. It is excluded
because a **univariate** filter cannot act on that redundancy — mutual
information ranks each feature against the label independently and is blind to
correlation between features — and because each additional arm costs roughly 15
hours of compute. The exclusion is recorded in
`policy.FEATURE_CONFIGS_CONSIDERED_AND_EXCLUDED` so that adding it later is
visibly a methodology change rather than a quiet extension.

---

## 4. Nesting structure

For each dataset × duplicate policy × model × feature configuration:

1. Construct the frozen 80/20 stratified split (seed 42). **The test set is
   sealed and never referenced.**
2. Create the outer 5-fold `StratifiedKFold(shuffle=True, random_state=42)` over
   the training portion.
3. For each outer fold:
   a. Hold the outer validation fold completely aside.
   b. Partition the outer **training** rows into five inner folds
      (`random_state=43`).
   c. For every pre-declared hyperparameter candidate, fit the pipeline
      `impute → select → scale (where needed) → estimator` on each inner
      training split and score the held-out inner split. **The selector is
      re-fitted inside every one of those fits**, on that split's training rows
      only.
   d. Select the configuration with the highest mean inner-fold AP; ties break
      to the earliest candidate.
   e. Select the five frozen thresholds from the winning configuration's inner
      out-of-fold scores.
   f. Refit the winner on the whole outer training fold — re-fitting the
      selector once more on those rows — and score the outer validation fold
      **exactly once**.
4. Concatenate the five outer-validation score sets into the cell's OOF frame.
5. Compute AP and the secondary metrics from those OOF predictions.

No feature-selection statistic, hyperparameter choice, threshold, imputation
median or scaling centre is ever computed from an outer-validation observation.

### Why hyperparameters are re-tuned inside every arm

Phase 7 chose its hyperparameters over all 21 features. Carrying those choices
into a 10-feature model would confound the feature effect with a
stale-configuration effect: a `max_features=0.3` forest means something
different at 21 features than at 10. Re-tuning inside each arm is what makes
ΔAP attributable to the feature reduction.

This does **not** make the feature configuration a tuned quantity. The arm is
fixed by the experimental design; only the hyperparameters are selected from
data, and only from outer-training data. Selecting the feature configuration
itself inside the fold would collapse the three arms into one winner per fold
and there would be no contrast left to report.

---

## 5. Preprocessing order

```
impute (median)  →  select (SelectKBest, MI)  →  scale (RobustScaler, LR/SVM only)  →  estimator
```

**After imputation** because mutual information cannot accept NaN, and Decision
4 keeps the five JM1 rows with missing counts.

**Before scaling** so that tree models and scaled models receive identical
feature sets in every fold. sklearn's continuous MI estimator already scales
each feature internally before its k-nearest-neighbour step, so this placement
changes the scores only by the estimator's own noise term — measured at
max |Δ| = 1.35 × 10⁻⁴ on JM1, with identical top-15 and top-10 sets either way.
Placing the selector before scaling makes that agreement **structural** rather
than a coincidence that happened to hold on the fold someone checked, and a test
asserts an SVM and a random forest select the same features on the same fold.

Phase 4–7 preprocessing is unchanged: `all_21_features` inserts no step at all,
so the baseline arm is the Phase 7 pipeline exactly.

---

## 6. Mutual-information reproducibility

Installed: **scikit-learn 1.9.0**.

- `discrete_features` is passed **explicitly as `False`** rather than left at
  `'auto'`. `'auto'` resolves to `False` for dense input anyway, so this changes
  nothing at runtime — it records the decision. **All 21 canonical metrics are
  treated as continuous.** Several are genuinely counts, but they are
  high-cardinality counts, and a discrete treatment would require binning
  choices this study has no basis to freeze. No discrete-feature mask is
  inferred or invented.
- `n_neighbors=3` (the library default, pinned).
- `random_state=42`. This is **not** optional: the continuous estimator adds a
  small random perturbation to separate tied values, so without a fixed seed the
  selected set varies between runs. Verified: two calls on the same fold return
  bit-identical scores; calls without a seed differ.

---

## 7. Experiment matrix and fit count

| | |
|---|---:|
| Datasets | 5 |
| Duplicate policies | 2 |
| Confirmatory models | 6 |
| Feature configurations | 3 |
| **Total cells** | **180** |

Verified programmatically by
`test_the_experiment_matrix_contains_exactly_one_hundred_and_eighty_cells`.

### Fits per cell

Inner fits = candidates × 5 inner folds × 5 outer folds; plus 5 outer refits.

| Model | Candidates | Fits per cell |
|---|---:|---:|
| `random_forest` | 12 | 305 |
| `hist_gradient_boosting` | 12 | 305 |
| `logistic_regression` | 8 | 205 |
| `gradient_boosting` | 10 | 255 |
| `xgboost` | 12 | 305 |
| `svm` | 12 | 305 |
| **Per dataset × policy × feature config** | | **1,680** |

### Two executable designs

The `all_21_features` arm is **procedurally identical** to Phase 7's 60
confirmatory cells — same seed, same folds, same search space, same pipeline.
This was verified, not assumed: re-running two Phase 7 cells through the Phase 8
code path reproduced the stored artefacts with identical row indices, labels and
fold assignments, and **ΔAP = 0.000 × 10⁰**.

| Design | Cells run | Fits | Projected wall-clock |
|---|---:|---:|---:|
| **A — reuse the Phase 7 baseline** *(default)* | 120 | **33,600** | **≈ 30.5 h** |
| B — recompute all three arms (`--rerun-baseline`) | 180 | 50,400 | ≈ 47.4 h |

Design A is the default. The runner records a SHA-256 of every Phase 7 artefact
it consumes in `phase8_manifest.json`, so a later change to Phase 7 is detected
rather than silently inherited.

**These projections are derived from Phase 7's realised per-cell times** (18.0 h
for 19,850 fits) scaled by per-model feature-reduction factors measured on JM1,
plus measured MI overhead (0.63 h per arm). They are not extrapolations from a
handful of sampled fits — an earlier Phase 7 projection made that way
underestimated the true cost by a factor of fifteen.

Measured feature-reduction factors (fit time at K features ÷ fit time at 21):

| Model | K=15 | K=10 |
|---|---:|---:|
| `gradient_boosting` | 0.765 | 0.671 |
| `xgboost` | 0.507 | 0.395 |
| `logistic_regression` | 0.899 | 0.499 |
| `hist_gradient_boosting` | 0.993 | 0.955 |
| `random_forest` | 1.003 | 0.896 |
| **`svm`** | **1.377** | **1.506** |

The SVM gets **slower** with fewer features: reduced dimensionality increases
class overlap, which increases the support-vector count and the number of SMO
iterations. Feature selection is not uniformly a speed-up, and the complexity
half of RQ6 must be answered in terms of model size and input dimensionality,
not fit time alone.

Cost is dominated by `gradient_boosting` (13.3 h across the two selected arms)
and `svm` (8.5 h); `gradient_boosting` on JM1 alone is over half the total.

---

## 8. Statistical family structure

**Primary comparison:** paired cluster bootstrap over feature-identical groups,
**2,000 resamples, 95% intervals, seed 42**, on the module-level OOF
predictions. The naive module-level bootstrap is retained as a secondary
sensitivity statistic, matching Phases 5–7.

**Pre-declared contrasts**, each against the all-features baseline:

- ΔAP₁₅ = AP(`mi_top_15`) − AP(`all_21_features`)
- ΔAP₁₀ = AP(`mi_top_10`) − AP(`all_21_features`)

**Confirmatory family:** dataset × duplicate_policy — **10 families**, each
holding 6 models × 2 contrasts = **12 comparisons**. **Holm–Bonferroni within
family, m = 12.** Total **120 confirmatory contrasts**.

Not used: BH-FDR (explicitly not approved in Phase 6); any
practical-significance cutoff (`PRACTICAL_SIGNIFICANCE_THRESHOLD` remains
`None`); any post-hoc filtering of which comparisons are "interesting".

---

## 9. OOF pairing

Every arm derives its outer folds from the same seeded splitter over the same
frozen split, so the baseline and feature-selected OOF frames describe the same
modules in the same order. This is **asserted before any contrast is computed**,
on `row_index`, `y_true` and `outer_fold`; a mismatch stops the run rather than
producing a contrast between different observations.

---

## 10. Stability analysis

For each dataset × duplicate policy × model × feature configuration, the
selected feature names are recorded **per outer fold**, and

> SelectionFrequency_j = (number of outer folds selecting feature *j*) / 5

is recorded for **every one of the 21 canonical features**, including those
never selected — a complete record rather than a list of winners.

**Selection frequency is not feature importance and carries no causal claim.**
Mutual information is univariate: it ranks each feature against the label
independently and is blind to redundancy between features. Since seven of these
metrics are deterministic functions of the base counts, a high-frequency set can
be largely a set of restatements of the same underlying quantity. Explainability
is Phase 9's question, addressed there with methods designed for it.

---

## 11. Artefact locations

| Artefact | Path |
|---|---|
| Tuned OOF predictions | `experiments/oof_feature_selection/{dataset}__{policy}__{model}__{feature_config}.csv` |
| Result rows | `experiments/results/phase8_results.csv` (900 rows: 180 cells × 5 threshold policies) |
| Per-fold detail | `experiments/results/phase8_fold_details.csv` (900 rows) |
| Selection frequency | `experiments/results/phase8_feature_selection.csv` (180 cells × 21 features) |
| Candidate scoreboard | `experiments/results/phase8_candidate_scoreboard.csv` |
| Run manifest | `experiments/results/phase8_manifest.json` |

`experiments/oof/` (340 files) and `experiments/oof_tuned/` (70 files) are
**never written to**. Phase 8 uses a third directory reached by its own
function; `write_fs_oof` raises if the resolved path falls under either earlier
directory, and the runner compares both listings before and after the grid and
aborts on any change.

---

## 12. Result schema

Phase 8 reuses `ExperimentRecord` unchanged. Every row identifies `dataset`,
`duplicate_policy`, `model`, `balancing`, `feature_config`, `n_features`,
`random_seed`, `cv_scheme`, `inner_cv_scheme`, `preprocessing`,
`primary_metric`, `status`, `error`, timing and `test_evaluated`, plus Phase
8 provenance: `selector`, `selector_params`, `selected_feature_count`,
`design_sha256`, `search_space_sha256`, `methodology_decision`,
`distinct_configs_across_folds` and `mean_selection_stability`.

**All `test_*` metrics remain NaN and `test_evaluated` remains False**, enforced
by the runner before it writes and by two tests.

---

## 13. The sealed test set

**The test set has never been evaluated.** It has been sealed since Phase 4 and
remains sealed through Phase 8. No Phase 8 code path reads `split.X_test` or
`split.y_test`; out-of-fold row indices are asserted to cover the training
partition only, and every `test_*` column is NaN by construction.

Test-set evaluation is Phase 11.

---

## 14. What Decision 12 forbids

1. Fitting the selector on the full dataset, the full training set before CV,
   outer validation rows, or test rows.
2. Selecting features once and then cross-validating.
3. Producing a global feature subset or a global hyperparameter configuration.
4. Carrying Phase 7 hyperparameters into a reduced feature set without
   re-tuning.
5. Adding a selector, a K value or a model after seeing results.
6. Treating selection frequency as causal or as feature importance.
7. Applying BH-FDR or any correction other than per-family Holm.
8. Introducing a practical-significance cutoff.
9. Overwriting any Phase 4–7 artefact.
10. Feature engineering, cross-project validation, SHAP, final model selection,
    or test evaluation.

---

## 15. Preflight verification

| Check | Result |
|---|---|
| 21 canonical features, frozen order | verified |
| Experiment matrix | 180 cells, verified programmatically |
| Selector placement | `impute → select → scale → model` (SVM/LR); `impute → select → model` (trees) |
| Scaled and unscaled models select identical features | verified |
| MI determinism under seed 42 | bit-identical across calls |
| Baseline arm reproduces Phase 7 | ΔAP = 0.000e+00 on two cells |
| Leakage demonstration | corrupting and flipping outer-validation rows leaves the selection unchanged |
| Smoke test | CM1 / primary / `logistic_regression` / `mi_top_10`, 205 fits, 18.0 s, 10 features |
| Phase 4–7 artefacts | 340 + 70 files, unchanged |
| Test metrics generated | none |
| Integrity tests | 39 passed |

**The full 180-cell experiment has not been run.**
