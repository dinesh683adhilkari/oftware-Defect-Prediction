# Methodology Freeze — Phase 3 → Phase 4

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

**Amendments to date:** none.
