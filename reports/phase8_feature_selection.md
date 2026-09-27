# Phase 8 — Feature Selection: Methodology (Decision 12)

**Status: COMPLETE.** The grid ran on 2026-09-25 (120 executed cells, 33,600
fits) and the statistical analysis on 2026-09-26 (120 paired contrasts). The
methodology in sections 1-15 was frozen **before** the grid ran and is unchanged;
the findings are in sections 16-19, which were written afterwards.

**The sealed test set was never evaluated.**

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
final model selection happens in Phase 8** — selection is **Phase 11**.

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
is **Phase 10's** question, addressed there with methods designed for it.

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

All preflight checks passed before the grid was authorised. The results follow.

---

# Results

*Sections 1–15 above were frozen before the grid ran. Everything below was
written after it, from the artefacts in §11 and
`reports/tables/phase8_*.csv`. No number here was chosen after seeing results,
and no methodology was changed.*

## 16. What was executed

| | |
|---|---:|
| Design cells | **180** (5 datasets × 2 policies × 6 models × 3 feature configurations) |
| Cells executed in Phase 8 | **120** (`mi_top_10`, `mi_top_15`) |
| Cells reused from Phase 7 | **60** (`all_21_features` reference arm) |
| Fits | 33,600 |
| Wall time | 17.22 h |
| Paired contrasts | **120** |
| Models trained during the statistical analysis | 0 |
| Test-set evaluations | **0** |

The `all_21_features` arm is procedurally identical to Phase 7's confirmatory
cells — same seed, same folds, same search spaces, same pipeline — so it was
reused rather than recomputed. This was **verified, not assumed**: re-running two
Phase 7 cells through the Phase 8 code path reproduced the stored artefacts with
identical row indices, labels and fold assignments and ΔAP = 0.000 × 10⁰, and all
60 reused artefacts were checked by SHA-256 against the hashes recorded in
`phase8_manifest.json` at run time.

**No SMOTE arm entered the 120 contrasts.** Every contrast carries
`balancing = none`; `hist_gradient_boosting + smote` is a Phase 7 exploratory
candidate and has no place in Phase 8.

### Pairing validation

Every one of the 120 contrasts was checked before its bootstrap ran, and
re-verified independently afterwards, on `row_index`, `outer_fold` and `y_true`.
All 120 passed. `ap_reference`, `ap_selected` and `delta_ap` recomputed from the
out-of-fold files matched the stored table to < 1e-12, and the stored fold-mean
AP was reproduced to **8.327 × 10⁻¹⁷** across all 120 cells.

## 17. Inferential results

| | Count |
|---|---:|
| Contrasts | **120** |
| Families × comparisons | **10 × 12** (m = 12) |
| Raw *p* < 0.05 (cluster) | 27 |
| **Holm-adjusted *p* < 0.05** | **9** |
| — favouring feature selection | **0** |
| — favouring all 21 features | **9** |
| Cluster interval excludes zero | 27 |
| Module interval excludes zero | 28 |

The two interval types disagree on **1 of 120** contrasts, so the
primary/secondary distinction changes no conclusion here.

### Overall effect by configuration

| Config | n | mean ΔAP | median | improved | raw *p* < .05 | **Holm *p* < .05** |
|---|---:|---:|---:|---:|---:|---:|
| `mi_top_15` | 60 | **−0.0125** | −0.0091 | 16/60 | 9 | **5** |
| `mi_top_10` | 60 | **−0.0139** | −0.0125 | 16/60 | 18 | **4** |

Both configurations have a negative central tendency, both improve only 16 of 60
cells, and the more aggressive reduction is the worse of the two.

### The nine contrasts that survive Holm

| Dataset | Track | Model | Config | ΔAP | 95% cluster CI | Holm *p* |
|---|---|---|---|---:|---|---:|
| KC1 | sensitivity | `xgboost` | `mi_top_15` | −0.0572 | [−0.0870, −0.0248] | < 0.001 |
| KC1 | sensitivity | `logistic_regression` | `mi_top_15` | −0.0553 | [−0.0850, −0.0210] | 0.009 |
| KC1 | sensitivity | `random_forest` | `mi_top_10` | −0.0526 | [−0.0746, −0.0268] | < 0.001 |
| KC1 | sensitivity | `random_forest` | `mi_top_15` | −0.0523 | [−0.0736, −0.0268] | < 0.001 |
| KC1 | primary | `logistic_regression` | `mi_top_15` | −0.0454 | [−0.0737, −0.0146] | 0.011 |
| KC1 | primary | `random_forest` | `mi_top_10` | −0.0422 | [−0.0658, −0.0191] | < 0.001 |
| JM1 | primary | `random_forest` | `mi_top_10` | −0.0282 | [−0.0407, −0.0160] | < 0.001 |
| JM1 | primary | `xgboost` | `mi_top_10` | −0.0244 | [−0.0403, −0.0092] | 0.011 |
| JM1 | sensitivity | `xgboost` | `mi_top_15` | −0.0086 | [−0.0145, −0.0032] | 0.024 |

**All nine favour the full 21-metric set. Not one contrast in 120 shows a
Holm-significant benefit from feature selection.**

All nine arise on KC1 (6) and JM1 (3) — the datasets with the sample size to
resolve effects of this magnitude. As in Phases 6 and 7, this is a statement
about power: the largest point estimates in the grid occur elsewhere and are not
significant.

### The strongest effects are not the significant ones

| | Dataset / Track / Model / Config | ΔAP | 95% cluster CI | raw *p* | Holm *p* |
|---|---|---:|---|---:|---:|
| Largest positive | PC1 / sensitivity / `svm` / `mi_top_10` | **+0.0963** | [+0.0092, +0.1708] | 0.026 | 0.312 |
| 2nd | CM1 / primary / `gradient_boosting` / `mi_top_10` | +0.0596 | [−0.0712, +0.1686] | 0.368 | 1.000 |
| Largest negative | KC2 / sensitivity / `gradient_boosting` / `mi_top_10` | **−0.0967** | [−0.1631, −0.0202] | 0.007 | 0.084 |
| 2nd | PC1 / primary / `gradient_boosting` / `mi_top_10` | −0.0851 | [−0.1558, −0.0107] | 0.027 | 0.324 |

The largest observed gain, +0.0963 AP on PC1 with an SVM, has an interval of
[+0.009, +0.171] and does not survive correction within its family. Reporting it
as a finding would be reporting noise.

## 18. Dataset-level effects

Mean ΔAP over the six models:

| Dataset | Track | `mi_top_10` | `mi_top_15` |
|---|---|---:|---:|
| CM1 | primary | **+0.0241** | −0.0033 |
| CM1 | sensitivity | **−0.0456** | −0.0347 |
| JM1 | primary | −0.0180 | −0.0093 |
| JM1 | sensitivity | −0.0085 | −0.0057 |
| KC1 | primary | −0.0293 | −0.0110 |
| KC1 | sensitivity | −0.0335 | −0.0324 |
| KC2 | primary | −0.0082 | −0.0134 |
| KC2 | sensitivity | −0.0215 | −0.0118 |
| PC1 | primary | −0.0272 | **+0.0034** |
| PC1 | sensitivity | **+0.0290** | −0.0066 |

**Seventeen of twenty cells are negative.** The three positive ones illustrate
the instability rather than an exception to it: CM1 `mi_top_10` is +0.0241 in the
primary track and −0.0456 in the sensitivity track, and PC1 `mi_top_10` is
−0.0272 primary and +0.0290 sensitivity. The same dataset and the same
configuration reverse sign under a defensible change in duplicate policy, so
neither value is a finding.

## 19. Selection stability, limitations and conclusion

### What the filter selected

Mean selection frequency across 60 cells x 5 outer folds:

| Config | Most frequently selected | Least frequently selected |
|---|---|---|
| `mi_top_10` | `uniq_Opnd` 0.88, `v` 0.86, `lOCode` 0.76, `loc` 0.74, `total_Opnd` 0.68 | `iv(g)` 0.26, `l` 0.24, `v(g)` 0.16, `ev(g)` 0.02, `lOCodeAndComment` 0.00 |
| `mi_top_15` | `uniq_Opnd` 0.98, `v` 0.98, `total_Opnd` 0.94, `lOCode` 0.92, `loc` 0.92 | `iv(g)` 0.58, `branchCount` 0.44, `lOComment` 0.42, `lOCodeAndComment` 0.12, `ev(g)` 0.10 |

**No feature was selected in every fold of every cell** under either
configuration. `lOCodeAndComment` was never selected at K = 10.

The high-frequency set is dominated by size and volume measures
(`loc`, `lOCode`, `v`, `uniq_Opnd`, `total_Opnd`) while the cyclomatic-complexity
family (`v(g)`, `ev(g)`, `iv(g)`) is consistently dropped. **This is a record of
what a univariate filter did, not a measure of feature importance and not a
causal claim.** Mutual information ranks each feature against the label
independently and is blind to redundancy, and `v` is a deterministic function of
the same operator and operand counts as `uniq_Opnd` and `total_Opnd` — so the
selected set is partly a set of restatements of one underlying quantity.
Explainability is **Phase 10's** question.

### Limitations

1. **Power.** Only KC1 and JM1 produced Holm survivors. For CM1, KC2 and PC1 the
   correct statement is *"no effect was detectable"*, not *"no effect exists"*.
2. **Holm with m = 12** is strict and was frozen before results were seen.
3. **Cell-level effects do not replicate** across duplicate policies, including
   both dataset-level sign reversals above.
4. **One filter, two K values.** `mi_top_5` was considered and excluded before
   the grid ran (§3); other selectors (wrapper, embedded, correlation) were
   excluded by design because they cannot be model-independent across six models.
5. **Univariate selection cannot exploit redundancy**, which is the most likely
   reason reduction hurt: dropping one Halstead restatement leaves the others,
   while dropping a genuinely distinct signal such as the complexity family
   costs information.
6. **Fit time is not a complexity saving here.** The SVM is measurably *slower*
   at 10 and 15 features (§7), because reduced dimensionality increases class
   overlap and the support-vector count.
7. **No test-set evidence.** Phase 11 has not occurred.

### Conclusion

**RQ6: on these five datasets, with these six tuned models, mutual-information
feature selection did not improve ranking quality and in nine cases measurably
degraded it.** `all_21_features` remains the reference configuration and is
carried forward.

No model has been selected — selection is **Phase 11**. The next phase is
**Phase 9, Cross-Project Evaluation (RQ5)**, followed by **Phase 10,
Explainability (RQ4)**.
