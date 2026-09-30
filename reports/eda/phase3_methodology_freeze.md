# Methodology Freeze

**Status: FROZEN.**

| | |
|---|---|
| **Frozen on** | 2026-09-05 |
| **Approved by** | Researcher (project supervisor of record) |
| **Frozen against repository state** | `5a66cc704db863d4bc79bc591eaaaca1cf31eb57` (`5a66cc7`) |
| **Evidence base** | [`phase3_eda_report.md`](phase3_eda_report.md), [`phase3_preprocessing_recommendation.md`](phase3_preprocessing_recommendation.md), `reports/tables/*.csv` |
| **Machine-readable form** | [`src/sdp/policy.py`](../../src/sdp/policy.py) |
| **Enforced by** | `tests/test_policy.py` |

The commit that *records* this freeze is necessarily later than the commit the
decisions were taken against; `5a66cc7` is the state of the evidence at the time
of approval.

---

## Why this document exists

A methodology recorded only in prose drifts. A later phase changes a default, and
the written protocol and the executed protocol diverge without anyone noticing —
which is exactly how a study ends up reporting a procedure it did not follow.

Every decision below is therefore recorded three times:

1. **Here**, in prose, with its rationale and the evidence behind it.
2. **In `src/sdp/policy.py`**, as frozen constants and a `DECISIONS` tuple.
3. **In `tests/test_policy.py`**, which asserts the decisions still hold.

Changing a policy now breaks the test suite. That makes the change deliberate,
visible in a diff, and impossible to make silently.

---

## The seven frozen decisions

### Decision 1 — Duplicate policy: dual-track

**Decision.** The **primary** analysis uses the original datasets with no rows
removed. A **sensitivity** analysis uses a derived copy of each dataset with
exact duplicate rows removed. Both tracks are declared in advance and both are
reported.

**Rationale.** Duplicated rows have roughly half to a third the median `loc` of
their dataset (KC1: 4 vs 9; JM1: 7 vs 23), so duplication is concentrated in
small modules and is consistent with the 21-metric suite being unable to
distinguish them — not with transcription error. Deleting them would assert
something the evidence does not support. Keeping them silently would leave KC1
results inflated by an unknown amount (42.53 % exact duplicates). Running both
tracks converts the threat into a measured quantity: **the gap between the tracks
is the estimate of duplication bias.**

**Forbidden.** Removing near-duplicates in either track · removing
conflicting-label groups · choosing a track after seeing which produces better
results · applying de-duplication inside a cross-validation fold · modifying
`data/raw`.

**Implementation.** `sdp.policy.DUPLICATE_POLICIES` is a closed set of exactly
two values, `primary_all_rows` and `sensitivity_exact_dedup`.
`apply_duplicate_policy()` is the only way to obtain a track, and
`assert_policy_invariants()` fails if either track removes anything it should
not.

---

### Decision 2 — Conflicting labels: retain

**Decision.** Retain all feature-identical observations carrying conflicting
labels, in **both** tracks. Report them as a threat to validity and quantify
their effect.

**Rationale.** 121 conflict groups span the five datasets, covering 22.61 % of
KC2's rows and 12.00 % of KC1's. Removing them would select observations on
whether they are easy or hard for a classifier — flattering every model without
improving any. Majority-vote resolution is unavailable on the evidence: **44 of
the 121 groups (36 %) are tied**, so the outcome would be decided by an arbitrary
tie-break. The resulting accuracy ceiling is a property of the data, to be
reported rather than engineered away.

**Forbidden.** Deleting conflict groups · majority-vote resolution · random label
selection · manual relabelling.

**Implementation.** `assert_policy_invariants()` verifies that the number of
conflicting-label groups is **unchanged** by either track. De-duplication reduces
a conflict group to one row per label, so the group still carries two labels and
still counts. Verified for all five datasets at build time: 1→1, 88→88, 20→20,
6→6, 6→6.

---

### Decision 3 — D′′ (D2) datasets: sensitivity/reference only

**Decision.** CM1, JM1, KC1, KC2 and PC1 are the main study population.
CM1_D2, JM1_D2, KC1_D2 and PC1_D2 are sensitivity/reference datasets only.

**Rationale.** KC2 has no D′′ counterpart, so a D′′-primary study would cover
four datasets rather than the five required. The cleaning also shifts the
population toward larger modules — KC1's median `loc` rises 9 → 20 and its median
Halstead effort 213.97 → 1600.17 (+648 %) — so its higher defect rate
(15.46 % → 25.30 %) follows from studying bigger modules, not from discovering
more defects.

**Forbidden.** Using a D′′ variant as a primary dataset · describing D′′ as
"better data" rather than as a different population · comparing a D′′ result with
a primary result without stating the population difference.

---

### Decision 4 — JM1 missing values: retain, impute in-pipeline

**Decision.** Retain the five affected JM1 observations. Missing values are
handled inside the modelling pipeline, with any imputer **fitted on the training
portion or fold only**. The strategy is documented in the model metadata.

**Rationale.** Five rows (0.046 %) each lack the same five columns — `uniq_Op`,
`uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount` — so the missingness is
systematic rather than scattered. Three of the five are defective, but at n = 5
that ratio carries no statistical weight. Dropping them would discard three
minority-class examples; imputing in place would put fitted values into stored
data.

**Forbidden.** Imputing into `data/raw` · imputing on the full dataset before
splitting · dropping the rows silently.

**Note for Phase 4.** All five rows survive de-duplication, so both tracks carry
them (`rows_with_missing_before` = `rows_with_missing_after` = 5 for JM1 in
`PROVENANCE.json`).

---

### Decision 5 — PC1 `loc = 0` rows: retain and document

**Decision.** Retain all 48 observations. Document them as source-data,
stub-like records. Revisit through sensitivity analysis later if they prove
influential.

**Rationale.** All line counts are zero while `v(g)` and `branchCount` sit at 1 —
the minimum attainable for a connected control-flow graph, not a measurement.
Only 6 distinct patterns underlie the 48 rows, and none is labelled defective.
They read as empty or stub module records, not corrupted measurements. Removing
them would drop 4.33 % of PC1 — including 48 confirmed non-defective examples
from an already severely imbalanced dataset — on a definitional argument.

**Forbidden.** Deleting the rows at this stage · calling them corrupt without
evidence.

**Watch item for Phase 10.** Their uniform non-defective labelling means a model
may learn "all-zero line counts ⇒ non-defective", which is a property of this
recording convention rather than a fact about software. Check whether `loc` or
the line-count metrics dominate PC1's attributions.

---

### Decision 6 — Skewness, outliers and scaling

**Decision.** No observation is removed for being statistically extreme, and no
dataset-wide transformation is applied. Scaling and transformation, where a model
requires them, are steps **inside a model-specific pipeline, fitted on training
data only**. Tree-based models receive no scaling.

**Rationale.** All 105 dataset × feature combinations are right-skewed
(1.05–46.21). A 9–10 % outlier rate at the median feature is the 1.5 × IQR fence
behaving as designed on skewed count data, not evidence of corruption — a large,
genuinely complex module is a valid extreme observation. Tree ensembles are
invariant to monotone transformations, so scaling them adds nothing and costs
interpretability.

**Forbidden.** Removing rows for exceeding a Tukey fence · transforming the
stored datasets · fitting a scaler on the full dataset or on the test set.

---

### Decision 7 — KC1 / KC2 reporting caveat

**Decision.** Every per-dataset result for KC1 and KC2 is reported alongside its
duplicate rate and conflict-row share, and the influence of that structure is
**quantified through the sensitivity track** rather than merely noted.

**Rationale.** KC1 carries 42.53 % exact duplicates and 12.00 % conflicting rows;
KC2 carries 28.16 % and 22.61 %. A strong result on either dataset is
uninterpretable without that context, and the uneven duplicate rates across
datasets contaminate the cross-dataset comparison in RQ2, not only the individual
scores.

**Forbidden.** Reporting a KC1 or KC2 result without its duplicate context ·
presenting the duplication as a generic limitation without numbers.

---

## Derived datasets produced under this freeze

Built by `scripts/03_build_derived_datasets.py`, written to
`data/interim/sensitivity_dedup/`. **`data/raw/` was checksum-verified before and
after the build and is unchanged.**

| Dataset | Rows before → after | Removed | Defect % before → after | Conflict groups |
|---|---|---:|---|---:|
| CM1 | 505 → 456 | 49 (9.70 %) | 9.50 → 10.31 | 1 → 1 |
| JM1 | 10,885 → 8,912 | 1,973 (18.13 %) | 19.35 → 22.52 | 88 → 88 |
| KC1 | 2,109 → 1,212 | 897 (42.53 %) | 15.46 → 25.99 | 20 → 20 |
| KC2 | 522 → 375 | 147 (28.16 %) | 20.50 → 28.00 | 6 → 6 |
| PC1 | 1,109 → 954 | 155 (13.98 %) | 6.94 → 7.34 | 6 → 6 |

Every row count matches the Phase 3 hypothetical exactly, and every conflict-group
count is preserved — the two arithmetic checks that Decisions 1 and 2 were
honoured.

**Checksums** (`data/interim/sensitivity_dedup/MANIFEST.sha256`):

```
c606282828d1def4b07d620b0c81a8acfff6cd45d35f6d2b0d9871c9201f0fc8  CM1_dedup.csv
74deb1cadaa8a0939daab3226b002975190c0557f1788b8c5835409216e6b128  JM1_dedup.csv
53e3360046bb4ef5f2f0e0bbded641d66cf09324d427398e153563ffa42162e0  KC1_dedup.csv
854c54d8220dbfb540058ae6fa190b3260ccb1c0bbab8caa806c6dd06d137faf  KC2_dedup.csv
eed8f3c768d3a4a4f7044c805fee9c0502aa24da254ae162e37b57bb9fc0d36c  PC1_dedup.csv
```

**Transformation.** `pandas.DataFrame.drop_duplicates(keep="first")` over all 21
canonical features **and** the target column. A row is removed only if an earlier
row is identical in every one of them. `keep="first"` is immaterial precisely
because the rows are identical. No randomness is involved, so the output is
deterministic.

**The primary track is deliberately not materialised.** It is the unmodified data
in `data/raw`, loaded through `sdp.datasets.load_dataset`. Writing a second copy
would create a file that could drift from the source it claims to be.

Full provenance — including the exact removed row indices for every dataset — is
in `data/interim/sensitivity_dedup/PROVENANCE.json`.

---

## What Phase 4 may and may not do

**May not**, without amending this document and `src/sdp/policy.py`:

- remove near-duplicates, conflicting-label groups, outliers, PC1's `loc = 0`
  rows, or JM1's incomplete rows;
- add a third duplicate policy;
- make D′′ the primary population;
- modify anything under `data/raw/`;
- report a KC1 or KC2 result without its duplicate context.

**Must**, from Phase 4 onward:

- fit every parameter-learning transformation — imputation, scaling, resampling
  (SMOTE and all variants), feature selection — **inside the training folds**,
  via `imblearn.pipeline.Pipeline`;
- keep the held-out test set untouched until final evaluation;
- apply the duplicate policy **before** the train/test split, identically to both
  partitions, since it defines the population rather than transforming features;
- record `duplicate_policy` as a column in
  `experiments/results/model_results.csv`, so no result row is ambiguous;
- use a single policy for both source and target in cross-project experiments
  (RQ5) — mixing policies across a transfer pair would confound the comparison.

---

## Amendment procedure

This freeze is not immutable, but it is not silently changeable either. To amend:

1. State the new evidence that justifies the change.
2. Update `src/sdp/policy.py` and this document together, in the same commit.
3. Update `tests/test_policy.py`; the suite must fail before the change and pass
   after it.
4. Record the amendment date and the superseded decision below.
5. Re-run any completed experiment affected by the change, or mark its results as
   pertaining to the superseded protocol.

**Amendments to date:** none. Decisions 1-7 are unchanged.

**Additions to date:**

| Date | Added | Approved for | Note |
|---|---|---|---|
| 2026-09-05 | **Decision 8** - decision-threshold policy | Phase 5 | Addition, not an amendment. Decisions 1-7 untouched. |
| 2026-09-05 | **Decision 9** - statistical comparison protocol | Phase 5 | Addition, not an amendment. Decisions 1-7 untouched. |
| 2026-09-06 | **Decision 10** - class-imbalance handling | Phase 6 | Addition, not an amendment. Decisions 1-9 untouched. |
| 2026-09-22 | **Decision 11** - hyperparameter tuning | Phase 7 | Addition, not an amendment. Decisions 1-10 untouched. |
| 2026-09-23 | **Decision 12** - feature selection | Phase 8 | Addition, not an amendment. Decisions 1-11 untouched. |
| 2026-09-27 | **Decision 13** - cross-project evaluation | Phase 9 | Addition, not an amendment. Decisions 1-12 untouched. |
| 2026-09-28 | **Decision 14** - explainability | Phase 10 | Addition, not an amendment. Decisions 1-13 untouched. |
| 2026-09-29 | **Decision 15** - global final model selection | Phase 11 | Addition, not an amendment. Decisions 1-14 untouched. |

---

## Decisions added for Phase 5

Both were approved on 2026-09-05, before any Phase 5 experiment was run. They are
**additions**, not amendments: Decisions 1-7 above are unchanged, and
`tests/test_policy.py::test_decisions_one_to_seven_are_unchanged_by_phase_5`
asserts it.

### Decision 8 - Decision-threshold policy

**Decision.** The decision threshold is a **fitted parameter of the classifier**,
not a reporting convention. It is selected inside nested cross-validation: an
inner 5-fold split of each outer training fold supplies the scores the threshold
is chosen from, and the outer validation fold is then scored with it. The primary
criterion is **MCC maximisation**; **F1-max** and review-budget operating points
at the **top 10 %** and **top 20 %** of modules are also reported. **Accuracy is
never used to choose a threshold.** Thresholds govern practical operating-point
metrics **only** - model selection remains based on threshold-free average
precision. The final numeric threshold for the selected model is fitted in
**Phase 11** on the full training portion, immediately before the single test
evaluation.

**Rationale.** Phase 4 reported F1, recall and MCC at the estimators' default 0.5
cutoff, which is arbitrary against a 6.94-20.50 % positive class and produced a
best non-trivial recall of 0.327; on CM1 the SVM predicted no positives at all
while still ranking at 2.35x the no-skill baseline. Those numbers described the
cutoff, not the model. More decisively, the policy is a **prerequisite for Phase
6**: resampling shifts the score distribution, so comparing balancing strategies
at a fixed 0.5 cutoff would measure how far resampling pushed scores across 0.5
rather than whether it improved the model. Nesting is required because selecting
a threshold on the same out-of-fold scores used to report threshold-dependent
metrics is selection on the evaluation set.

**Forbidden.** Selecting a threshold on outer validation folds - or on the sealed
test set - optimising a threshold for accuracy - using threshold-dependent
metrics to choose between models - freezing the final numeric threshold before
Phase 11.

**Implementation.** `sdp.policy.THRESHOLD_POLICIES` is a closed set of five;
`validate_threshold_policy()` raises on `"accuracy"` by name.
`sdp.thresholds.select_threshold()` is the only selector, and
`sdp.experiment.nested_cross_validate()` calls it with inner-fold scores only.

### Decision 9 - Statistical comparison protocol

**Decision.** The primary model comparison is a **paired bootstrap over
out-of-fold predictions**, with the **module** as the unit of analysis within
each dataset x duplicate-policy track, **2 000 resamples** and **95 % intervals**.
A **cluster bootstrap** resampling feature-identical groups is reported alongside
the naive instance bootstrap. Four pairwise comparisons are **pre-declared** -
random_forest against majority, logistic_regression, hist_gradient_boosting and
xgboost - and **Holm-corrected**. Effect sizes (delta AP, delta AP-lift, Cliff's
delta) are reported with intervals. Friedman/Nemenyi across the five datasets may
be reported as a **secondary** analysis, carrying an explicit statement of its
power.

**Rationale.** Cross-validation folds share training data, so a naive paired
t-test over folds understates variance and inflates Type I error. With five
datasets, an exact paired signed-rank test has a minimum two-sided p-value of
**2/2^5 = 0.0625** - so **no pairwise comparison across datasets can reach
p < 0.05, whatever the data** - and the Nemenyi critical difference for k=9, N=5
is about **5.37** on a 1-9 rank scale, which can separate only the extremes. The
module is the real sampling unit; bootstrapping it yields intervals rather than
unattainable p-values. Pre-declaring the comparison set is what makes the
multiplicity correction meaningful.

**Forbidden.** Naive paired t-tests over CV folds - confirmatory significance
claims from five-dataset Wilcoxon tests - reporting p < 0.05 from any n=5 paired
test - adding comparisons to the pre-declared set after seeing results - choosing
a practical-significance threshold from observed results.

**No practical-significance threshold is frozen.** The Phase 5 plan proposed
delta AP-lift >= 0.25. The researcher rejected it as arbitrary and required any
such value to be grounded in the literature. A search of this repository found no
effect-size or practical-performance reference - the research report's References
section is empty by design, and the only citations recorded anywhere are the two
dataset-provenance entries in `sdp.datasets`. **No defensible external value
exists, so none is used.** `PRACTICAL_SIGNIFICANCE_THRESHOLD` is `None`, Phase 5
reports magnitudes with 95 % intervals and discusses practical importance in
prose, and a test asserts the constant stays `None`. If a grounded value emerges
from the literature review it may be added through the amendment procedure below.

---

## Decision added for Phase 6

Approved on 2026-09-06, before any Phase 6 experiment was run. It is an
**addition**: Decisions 1-9 are unchanged, and
`tests/test_policy.py::test_decisions_one_to_seven_are_unchanged_by_later_phases`
asserts it.

### Decision 10 - Class-imbalance handling

**Decision.** Phase 6 evaluates exactly **four** balancing strategies: `none`,
`class_weight`, `random_oversample` and `SMOTE`. **Undersampling is excluded.**
Balancing occurs strictly inside each training fold, through
`imblearn.pipeline.Pipeline`, in **both** the inner (threshold-selection) and the
outer (evaluation) loop. Validation folds, outer out-of-fold observations and the
sealed test set are never balanced, reweighted or otherwise modified. The feature
set remains frozen at all 21 metrics.

The grid is 5 datasets x 2 duplicate policies x 9 models x 4 balancing strategies
= **360 cells**, of which **340 are fitted** and **20 are recorded as
`not_applicable`** (`class_weight` is undefined for k-NN and the majority
baseline and is **never** silently substituted with `none`). Each cell is
reported at all five frozen threshold policies, giving **1,800 result rows**
(1,700 fitted, 100 not-applicable).

Nested threshold selection follows the Phase 5 protocol unchanged and is
**re-selected independently within every balancing cell**; a threshold is never
reused across strategies. The primary model-selection metric remains **average
precision**. The seed remains 42. **No Phase 6 result evaluates the sealed test
set.**

**How `class_weight` is realised.** It is a strategy name, not a parameter name,
and three estimator groups implement it three ways - verified against the
installed estimators rather than assumed:

| Mechanism | Models |
|---|---|
| `class_weight="balanced"` constructor argument | logistic_regression, decision_tree, random_forest, hist_gradient_boosting, svm |
| `scale_pos_weight = n_negative / n_positive` | xgboost (has no `class_weight` parameter) |
| balanced `sample_weight` passed to `fit` | gradient_boosting (has no `class_weight` parameter; scikit-learn implements class weighting internally as sample weights, so this is exactly equivalent) |
| **not applicable** | k-NN (accepts neither), majority baseline (accepts `sample_weight`, but weighting it would make it predict the *minority* class and destroy the reference floor it exists to provide) |

Every mechanism derives its weights from the training fold alone, inside `fit`.

**Rationale.** RQ3 is the only research question not yet answered by evidence, and
it could not be answered before Phase 5: resampling shifts the score
distribution, so comparing strategies at a fixed 0.5 cutoff would measure how far
resampling pushed scores across 0.5 rather than whether the model improved.
Decision 8 removes that confound. Undersampling is excluded on measured grounds:
CM1's training portion holds 38 positives, so balancing by removal would leave
about 76 training rows and variance would swamp any signal. SMOTE is retained
despite a known risk - it interpolates between count-valued metrics that satisfy
deterministic identities such as `n = total_Op + total_Opnd`, so it can generate
observations that are not merely unobserved but arithmetically impossible -
because excluding the most widely used method in this literature would be a
larger gap than including it with its infeasibility rate measured and reported.

**Forbidden.** Balancing before the train/test split - balancing, reweighting or
modifying validation, out-of-fold or test observations - fitting a sampler using
validation or test rows - reusing a threshold across balancing strategies -
substituting `none` for an inapplicable strategy - clipping, rounding, repairing
or discarding infeasible synthetic observations - adding a balancing strategy or
a primary comparison after seeing results - treating the five threshold policies
as independent confirmatory hypotheses - applying BH-FDR or any multiplicity
correction other than per-family Holm to the primary balancing comparisons -
hyperparameter tuning, feature selection, feature engineering, cross-project
validation, SHAP, or final test evaluation.

### Statistical comparison structure (frozen with Decision 10)

**Estimand.** For fixed (dataset, duplicate policy, model) and strategy *s*:
**Delta(s) = AP(s) - AP(none)**, on the **same out-of-fold observations** -
identical row set, identical labels, same algorithm, two training regimes.

AP-lift is reported but is **not independent evidence**: within a family the OOF
rows are identical, so prevalence is identical and Delta-lift = Delta-AP /
prevalence exactly.

**Families.** The confirmatory multiplicity family is the **(dataset x duplicate
policy)** pair - **10 families**. Each contains 3 contrasts x 9 models = **27
nominal** comparisons, of which **25 are performed** (two `class_weight`
contrasts per family are not applicable). **270 nominal, 250 performed.**

**Holm's m = 25**, the number of comparisons actually performed in the family.
A hypothesis never tested cannot be falsely rejected, and using 27 would inflate
every adjusted p-value by 27/25 to account for tests that do not exist. Ruled by
the researcher on 2026-09-06.

**BH-FDR is not used.** It was proposed and explicitly not approved. Per-family
Holm is the sole confirmatory multiplicity correction.

**The five threshold policies are not confirmatory hypotheses** and do not enter
the multiplicity count. The confirmatory estimand, AP, is threshold-free and
takes one value per cell regardless of which threshold policy is reported.
Threshold-dependent metrics (MCC, F1, precision, recall) are **secondary
operating-performance analyses**, reported with intervals and **without p-values
or correction**.

**Cluster-bootstrap inference is primary; the naive bootstrap is secondary.**
Strategy-vs-strategy comparisons are **secondary and descriptive**, with no
p-values and no correction, and are never added to the confirmatory family.

### SMOTE feasibility audit (frozen with Decision 10)

Fold-local, training rows only, no inspection of validation, out-of-fold or test
observations. **Nothing is clipped, rounded, repaired, regenerated or discarded.**

| Group | Checks |
|---|---|
| **A - frozen integrity rules** | `n = total_Op + total_Opnd` - `v(g) >= 1` - `loc > 0` - no negative value - `uniq_Op <= total_Op` - `uniq_Opnd <= total_Opnd` |
| **B - integrality** | strictly integer (`lOCode`, `lOComment`, `lOBlank`, `lOCodeAndComment`): any fractional value is an artefact. Nominally count (`loc`, `v(g)`, `ev(g)`, `iv(g)`, `n`, `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount`): fractional in up to 0.19% of *real* rows, so reported beside the fold's own baseline. Continuous (`v`, `l`, `d`, `i`, `e`, `b`, `t`): no integrality check |
| **C - range** | values outside the fold's training `[min, max]` |
| **D - observed bounds** | all metrics >= 0; `v(g)`, `ev(g)`, `iv(g)`, `branchCount` >= 1 |

Every rate is reported **beside the same rate measured on the fold's real
training rows**, because judging synthetic points against zero would blame SMOTE
for infeasibility already present in the source data.

---

## Decision added for Phase 7

Approved on 2026-09-22, before any Phase 7 experiment was run. It is an
**addition**: Decisions 1-10 are unchanged. The full Phase 7 record, including
the search spaces and the fit budget, is in
[`phase7_methodology_freeze.md`](phase7_methodology_freeze.md).

### Decision 11 - Hyperparameter tuning

**Decision.** Phase 7 tunes exactly **seven** model x balancing candidates -
six **confirmatory** (`random_forest`, `hist_gradient_boosting`,
`logistic_regression`, `gradient_boosting`, `xgboost` and `svm`, each with
`balancing=none`) and one **exploratory** (`hist_gradient_boosting` with SMOTE)
- across the five datasets and both duplicate policies: **70 cells, 19,850
fits**. Each estimator has a bounded, pre-declared search space in
`sdp.tuning.SEARCH_SPACES`; the candidate list is generated deterministically
from seed 42 and frozen before the grid runs. Selection is by **mean inner-fold
average precision**, ties broken by candidate order.

Tuning is **nested**: within each outer training fold an inner 5-fold search
selects a configuration, that configuration's inner out-of-fold scores then
select the five frozen thresholds, and the configuration is refitted on the
whole outer training fold and scored **once** on the untouched outer validation
fold. Hyperparameters are selected **per outer fold** and are never collapsed
into one global choice; their stability across folds is measured and reported
instead.

The primary estimand is paired **delta AP = AP(tuned) - AP(untuned)** on
identical out-of-fold observations. The confirmatory family is
dataset x duplicate_policy - **10 families, m = 6**. The exploratory candidate is
reported outside that family and never counted in it. The feature set remains
frozen at all 21 metrics, the seed remains 42, and **no Phase 7 result evaluates
the sealed test set.**

**Why the confirmatory set is unbalanced.** Phase 6 ran 250 paired contrasts;
six survived Holm and **all six favoured `none`**, with **zero** favouring any
balancing strategy. `class_weight` and `random_oversample` were each beaten
significantly and never won, so admitting them here would need a pre-declared
reason the evidence does not supply. `hist_gradient_boosting` + SMOTE was Phase
6's only positive signal (mean delta AP +0.0107) but survived Holm nowhere and
was the post-hoc best of 25 combinations, and its synthetic observations were
fractional in strictly-integer metrics 86.72% of the time - hence exploratory,
not confirmatory.

**Artefact isolation.** Phase 7 writes tuned out-of-fold scores to
`experiments/oof_tuned/`, a **separate directory** reached by a separate
function. Filenames deliberately coincide with the untuned ones; the directory
is what keeps them apart. Phase 6 lost two Phase 5 artefacts to a filename
collision and a third to a test that deleted what it had written, so a suffix
convention was judged insufficient.

**What Decision 11 lifts.** Decision 10 forbids "hyperparameter tuning, feature
selection, feature engineering, cross-project validation, SHAP, or final test
evaluation". Decision 11 lifts **only hyperparameter tuning**, **only** for
Phase 7, and only under the protocol above. Every other item on that list
remains forbidden.

---

## Decision added for Phase 8

Approved on 2026-09-23, before any Phase 8 experiment was run. It is an
**addition**: Decisions 1-11 are unchanged. The full Phase 8 record, including
the selector rationale and the fit budget, is in
[`phase8_feature_selection.md`](../phase8_feature_selection.md).

### Decision 12 - Feature selection

**Decision.** Phase 8 evaluates exactly **three** feature configurations -
`all_21_features` (no selector), `mi_top_15` and `mi_top_10` - against the six
Phase 7 **confirmatory** models, all with `balancing=none`, across five datasets
and both duplicate policies: **5 x 2 x 6 x 3 = 180 cells**. The selector is one
pre-declared model-independent filter, `SelectKBest(mutual_info_classif)` with
`discrete_features=False`, `n_neighbors=3` and `random_state=42`, placed inside
the pipeline **after median imputation and before robust scaling**.

The feature configuration is a **fixed experimental arm**, not a tuned choice;
within each arm the Phase 7 hyperparameter search is re-run independently per
outer fold, so a configuration is never assumed to remain optimal after feature
reduction. Per-fold hyperparameters and per-fold feature sets are never
collapsed into a global choice.

The primary estimand is paired **delta AP = AP(mi_top_k) -
AP(all_21_features)** on identical out-of-fold observations. The confirmatory
family is dataset x duplicate_policy - **10 families of 12** (6 models x 2
contrasts) - corrected by Holm within family, m = 12, giving **120 confirmatory
contrasts**. The seed remains 42, the 21 canonical features remain the only
feature source, and **no Phase 8 result evaluates the sealed test set.**

**Why a filter.** Six models are compared inside each arm. A wrapper would
select features using the estimator whose performance is then reported, and an
embedded importance would make `mi_top_10` mean a different ten features for a
forest than for an SVM - in either case the arms stop meaning the same thing
across models. Mutual information is preferred to a correlation filter because
Phase 3 found the metric distributions heavily skewed with several non-monotone
relationships.

**Why before scaling.** So that tree models and scaled models receive identical
feature sets in every fold. sklearn's continuous estimator scales each feature
internally, so the placement moves the scores only by the estimator's own noise
term (measured max difference 1.35e-04 on JM1, identical top-15 and top-10
sets); placing the selector first makes that agreement structural rather than
coincidental.

**K = 5 was considered and excluded.** The Halstead collinearity documented in
Phase 3 would justify a more aggressive K, but a univariate filter cannot act
on redundancy between features, and each extra arm costs roughly 15 hours. The
exclusion is recorded in `policy.FEATURE_CONFIGS_CONSIDERED_AND_EXCLUDED` so
that admitting it later is visibly a methodology change.

**Artefact isolation.** Phase 8 writes to `experiments/oof_feature_selection/`,
a **third** directory reached by its own function. `experiments/oof/` (340
files) and `experiments/oof_tuned/` (70 files) are never written to.

**What Decision 12 lifts.** Decisions 10 and 11 forbid "feature selection,
feature engineering, cross-project validation, SHAP, or final test evaluation".
Decision 12 lifts **only feature selection**, **only** for Phase 8, and only
under the protocol above. Every other item on that list remains forbidden.

---

## Decision added for Phase 9

Approved on 2026-09-27, before any Phase 9 experiment was run or any Phase 9
script was written. It is an **addition**: Decisions 1-12 are unchanged. The
full record is in [`phase9_methodology_freeze.md`](phase9_methodology_freeze.md).

### Decision 13 - Cross-project evaluation

**Decision.** Phase 9 evaluates transfer over all **20 ordered source-target
pairs** (A -> B, A != B) across the five primary datasets, for the six
confirmatory models with `balancing=none` and `all_21_features`, under both
duplicate policies: **240 transfer evaluations from 60 distinct source models**.
Source and target must share a duplicate policy (`assert_policies_match`).

For each source, model and policy, a configuration is selected by 5-fold inner
cross-validation over the **source training partition alone**, using the frozen
Phase 7 search spaces, then refitted on the whole source training partition. The
fitted pipeline - imputer and scaler included - is applied **unchanged** to the
**target's training partition**.

The primary estimand is paired **delta AP = AP(A->B) - AP(within-B)** on
identical target observations, against the Phase 7 within-project out-of-fold
artefacts. Inference uses the frozen paired cluster bootstrap (2,000 resamples,
95%, seed 42) with **target-side clusters**, module bootstrap secondary, and
Holm within **target x duplicate_policy** - **10 families, m = 24**.

**Why the target's training partition.** The protocol permits exactly one test
evaluation and it belongs to Phase 11. The within-project out-of-fold artefacts
cover every training row exactly once, so this is the only choice that permits a
paired contrast on identical observations; against a test partition no pairing
exists, because the target has no within-project test result before Phase 11.
Target test partitions also run as small as 75 rows.

**Why preprocessing is not refitted on the target.** A source-fitted scaler is
miscalibrated on a different project, and that miscalibration is part of the
transfer penalty a practitioner would experience. Repairing it would answer a
domain-adaptation question this study did not ask.

**Artefact isolation.** Phase 9 writes to `experiments/oof_cross_project/`, a
**fourth** directory. `experiments/oof/` (340), `experiments/oof_tuned/` (70)
and `experiments/oof_feature_selection/` (120) are never written to.

**Phase order, frozen.** Phase 9 cross-project evaluation; Phase 10
explainability; Phase 11 final model selection and the single sealed-test
evaluation.

**What Decision 13 lifts.** Decisions 10-12 forbid "cross-project validation,
SHAP, final model selection, test evaluation". Decision 13 lifts **only
cross-project validation**, **only** for Phase 9, under the protocol above.
Every other item remains forbidden.


---

## Decision added for Phase 10

Approved on 2026-09-28, before any Phase 10 experiment was run. It is an
**addition**: Decisions 1-13 are unchanged. The full record is in
[`phase10_methodology_freeze.md`](phase10_methodology_freeze.md).

### Decision 14 - Explainability

**Decision.** Phase 10 explains exactly **60 cells**: 5 datasets x 2 duplicate
policies x 6 confirmatory models, with `balancing=none` and
`all_21_features`. HGB+SMOTE remains exploratory and is excluded.

**D1 - the fitted model.** For each cell, **one deployable model**: inner
5-fold cross-validation over the **training partition only** using the frozen
Phase 7 search spaces (`00f3574d994d40ea`), selection by highest mean
inner-fold average precision under the frozen earliest-candidate tie-break,
then a **single refit on the complete training partition**. The five Phase 7
outer-fold models, library-default models and the eventual Phase 11 final model
are all excluded. No fitted model is persisted.

**D2 - the explained observations.** **Train-fitted and train-explained.** SHAP
values are computed on observations from the same training partition the model
was fitted on. No out-of-fold SHAP, no validation SHAP, no sealed-test SHAP.
This is an in-sample description of what the fitted model uses; **it is not an
unbiased estimate of generalisation and is not reported as one.**

**D3 - sampling.** Explained sample: **class-stratified min(n_train, 500)** at
seed 42, with the **same row indices for all six models within a cell** so that
within-cell comparisons rest on identical observations. Background: **100
class-stratified training observations** at seed 42. Neither may contain a test
observation. The cap binds in 6 of the 10 dataset x policy cells; the other
four explain every training row.

**D4 - raw artefacts.** One compressed `.npz` per cell under
`experiments/explainability/`, **60 in total**, each holding `shap_values`,
`row_index`, `feature_names` and `X_explained` plus provenance. No fitted model
object is stored.

**Explainer mapping** (frozen, empirically verified against the fitted
estimators): **TreeExplainer** for `random_forest`, `hist_gradient_boosting`,
`gradient_boosting` and `xgboost`; **LinearExplainer** for
`logistic_regression`; **PermutationExplainer** for `svm`, which both exact
explainers reject with `InvalidModelError`. An explainer is never substituted
silently - a configured explainer that fails raises `ExplainabilityError`.
`random_forest` verifiably returns per-class `(n, 21, 2)` output, from which
the positive-class slice is taken; every final matrix is validated as
`(n_explained, 21)`, finite, in canonical feature order.

**Beeswarm policy.** Beeswarm visualisations are produced **systematically for
all six confirmatory models**, twelve figures under the deterministic
convention `phase10_beeswarm_<model>__<duplicate_policy>.png`, fixed before any
result existed. No model is designated illustrative. Each dataset panel carries
its **own free x-axis**, because raw SHAP magnitudes are not comparable across
datasets.

**Comparability.** Raw SHAP magnitudes are **never** pooled or averaged across
models or datasets, and no overall feature ranking is produced from them. The
six models sit on different output scales, the SVM is explained through
`decision_function` and its attributions are signed margins, and prevalence
ranges from 6.99% to 28.00%. Cross-cell comparison uses **normalised
importance**, **within-cell rank**, **signed direction** and **rank
concordance** only.

### Model-selection firewall

> "Phase 10 explainability outputs are descriptive and must not be used as a
> criterion for Phase 11 model selection. Phase 11 selection criteria remain
> independently frozen. SHAP results must not be used to select a model, change
> hyperparameters, change the feature configuration, introduce balancing,
> change duplicate-policy definitions, or amend the Phase 11 selection rule."

> "The protocol and tests enforce this boundary where technically possible -
> Phase 10 emits no average precision, no performance metric and no model
> quality ranking, and tests assert this. The boundary is nevertheless a
> methodological prohibition on how results are used, not a guarantee that a
> reader cannot be influenced by them."

### Sealed-test firewall

Phase 10 must satisfy all nine: no module references the test feature matrix,
the test label vector, or the sealed-test evaluation helper; every explained
row index is below `n_train`; explanation data derives only from the training
partition; no test prediction is produced; no test performance metric is
produced; no test observation appears in a SHAP artefact; and provenance
records `test_evaluated = False`. These hold regardless of the fact that
`DatasetSplit` materialises the test partition for accounting purposes.

**What Decision 14 lifts.** Decisions 10-13 forbid "SHAP", "explainability
analysis" and "final model selection". Decision 14 lifts **only
explainability**, **only** for Phase 10, under the protocol above. Final model
selection and the sealed-test evaluation remain forbidden and belong to
Phase 11.

**Phase order, frozen.** Phase 9 cross-project evaluation; **Phase 10
explainability**; Phase 11 final model selection and the single sealed-test
evaluation.


---

## Decision added for Phase 11

Approved on 2026-09-29, before any sealed test partition was read. It is an
**addition**: Decisions 1-14 are unchanged.

### Decision 15 - Global final model selection and final evaluation

**Selection.** Phase 11 selects **one global model family** across the five
projects. The confirmatory universe is exactly `gradient_boosting`,
`hist_gradient_boosting`, `logistic_regression`, `random_forest`, `svm` and
`xgboost`, with `balancing=none`, `all_21_features` and
`duplicate_policy=primary_all_rows`. The HGB+SMOTE exploratory arm, the MI
feature-selection configurations, the D'' datasets and default-only models are
excluded, and no family is added.

**The selection statistic is POOLED out-of-fold average precision.** For each
family the nested-CV out-of-fold predictions of all five training partitions
are concatenated - every training observation contributing exactly one
prediction, **12,103** in total - and one average precision is computed. The
five dataset-specific out-of-fold AP values are reported **descriptively** and
are **never averaged** to make the selection: averaging APs measured at
prevalences from 6.99% to 28.00% would weight a 300-row project equally with an
8,708-row one and mix quantities on incomparable baselines.

**Tie rule.** Exact numerical ties break to the earlier family in the canonical
order above. No secondary metric is introduced. A difference in the fifteenth
decimal is a difference, not a tie - inventing a tolerance would be inventing a
second rule.

**Excluded evidence.** ROC-AUC, MCC, F1, accuracy, precision, recall, any
thresholded metric, Phase 8 feature-selection results, Phase 9 transfer
performance, Phase 10 SHAP output, Phase 4 rankings and Phase 7
tuned-versus-default deltas may none of them inform the selection.

**Sensitivity track.** `sensitivity_exact_dedup` may be reported descriptively
but **cannot determine the primary selection**.

**What "one global family" means.** One selection event, made once across all
five projects. It does **not** mean one pooled training table: Decisions 1 and
3 treat the five projects as different populations, so concatenating them would
create a sixth population the study never characterised. The selected family is
fitted **separately** to each dataset's complete training partition, with that
dataset's own final hyperparameters chosen by inner 5-fold CV on that training
partition alone. The five configurations may legitimately differ.

**Final threshold.** Decision 8 applies: **MCC maximisation** primary, with
`f1_max`, `budget_top10` and `budget_top20` reported. The threshold is fitted
from **training data only** - from the selected configuration's inner
out-of-fold scores over the complete training partition - immediately before
evaluation. Accuracy is never a criterion, and thresholded metrics never select
a model.

**Sealed test.** Only after selection, final fitting and final thresholding is
any test partition read: **one final evaluation event per dataset, five in
total**, for the single globally selected family. Test results are terminal and
feed nothing.

### Reconciling "exactly one test evaluation"

Phases 4-10 state that "the protocol permits exactly one test evaluation, for
the selected model". That wording was written when a single final model was
envisaged. Under Decision 15 the selected **family** is fitted per dataset, so
the accurate statement is:

> **one global model-family selection event, and five dataset-specific final
> sealed-test evaluation events - one per dataset, for that one family.**

This is a clarification of scope, not a relaxation: no dataset's test partition
is read more than once, and no family other than the selected one reaches any
test partition. Every existing `test_evaluated` assertion in the test suite is
scoped to a particular phase's own artefacts and none asserts a repository-wide
count, so **no existing test required modification.**

### Ordering firewall

The implementation enforces the order rather than documenting it. Sealed-test
evaluation is reached only through a `SealedTestGate`, which
`open_sealed_test_gate()` refuses to construct unless a family has been
selected and **every** dataset has both a fitted final model of that family and
a finite fitted threshold. `evaluate_on_sealed_test()` takes the gate as its
first positional argument, so no call site reaches test data without those
prerequisites. This constrains the code path; it is not a claim that a person
cannot load a split by hand.

**Selection cost.** Decision 15 prescribes nested CV under the frozen Phase 7
procedure. Phase 7 already executed exactly that procedure for these six
families on `primary_all_rows`, and persisted an out-of-fold prediction for
every training observation, so those artefacts are reused and verified by
SHA-256 - the same pattern Phase 8 used. Recomputing would cost about 8,400
fits and, the seed and procedure being frozen, must produce identical numbers.
