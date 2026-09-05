# Phase 3 — Exploratory Data Analysis Report

**Status:** complete. Investigation only — no dataset was modified, no row removed,
no value imputed, no feature dropped, and no model trained.

Every number below was produced by the scripts named beside it, run against the
checksum-verified files in `data/raw/`. Regenerate the whole phase with:

```bash
python scripts/03_run_eda.py
```

Each observation is labelled **[O]**, each diagnostic inference **[D]**. Decisions
are deferred to `phase3_preprocessing_recommendation.md` and require researcher
approval.

---

## 1. Dataset structure

`reports/tables/dataset_overview_eda.csv` · `scripts/03_run_eda.py`

All five primary datasets share one 21-metric schema (McCabe + Halstead) plus the
binary target `defective`. **[O]** No dataset contains a constant feature, a
duplicated column, or an infinite value.

| Dataset | Role | Rows | Defective | Defect % | Imbalance (neg:pos) | Missing cells | Distinct feature vectors |
|---|---|---:|---:|---:|---:|---:|---:|
| CM1 | primary | 505 | 48 | 9.50 | 9.52 | 0 | 455 |
| JM1 | primary | 10,885 | 2,106 | 19.35 | 4.17 | 25 | 8,824 |
| KC1 | primary | 2,109 | 326 | 15.46 | 5.47 | 0 | 1,192 |
| KC2 | primary | 522 | 107 | 20.50 | 3.88 | 0 | 369 |
| PC1 | primary | 1,109 | 77 | 6.94 | 13.40 | 0 | 948 |
| CM1_D2 | sensitivity | 327 | 42 | 12.84 | 6.79 | 0 | 327 |
| JM1_D2 | sensitivity | 7,720 | 1,612 | 20.88 | 3.79 | 0 | 7,720 |
| KC1_D2 | sensitivity | 1,162 | 294 | 25.30 | 2.95 | 0 | 1,162 |
| PC1_D2 | sensitivity | 679 | 55 | 8.10 | 11.35 | 0 | 679 |

**[O]** In every `_D2` variant, rows = distinct feature vectors. The published
cleaning leaves no repeated feature vector at all.

## 2. Class imbalance

`reports/tables/class_balance.csv` · `reports/figures/class_distribution.png`

| Dataset | Non-defective | Defective | Defect % | Majority-class accuracy |
|---|---:|---:|---:|---:|
| CM1 | 457 | 48 | 9.50 | **90.50 %** |
| JM1 | 8,779 | 2,106 | 19.35 | **80.65 %** |
| KC1 | 1,783 | 326 | 15.46 | **84.54 %** |
| KC2 | 415 | 107 | 20.50 | **79.50 %** |
| PC1 | 1,032 | 77 | 6.94 | **93.06 %** |

**[D]** The last column is the reason accuracy cannot be the selection metric. A
classifier that predicts "non-defective" for every module — recall 0, F1 0, of no
use to any engineer — scores between 79.50 % and 93.06 % accuracy. On PC1 it
would beat most published models on accuracy alone while finding nothing. This
is why `PRIMARY_METRIC` in `src/sdp/config.py` is PR-AUC, and why
`tests/test_config.py` fails the build if anyone sets it to accuracy.

**[D]** Imbalance severity is not uniform: PC1 (13.4:1) is over three times more
imbalanced than KC2 (3.9:1). RQ3 should therefore expect the effect of balancing
strategies to differ *between* datasets, not just between methods.

## 3. Duplicate structure

`reports/tables/duplicate_analysis.csv` · `reports/figures/duplicate_structure.png`

Terminology used throughout: an **exact duplicate row** repeats an earlier row in
both features and label; a **feature-identical group** is all rows sharing one
feature vector; a **conflict group** is a feature-identical group carrying more
than one label.

| Dataset | Rows | Exact duplicates | % | Largest group | Consistent groups | Conflict groups |
|---|---:|---:|---:|---:|---:|---:|
| CM1 | 505 | 49 | 9.70 | 7 | 31 | 1 |
| JM1 | 10,885 | 1,973 | 18.13 | **173** | 581 | 88 |
| KC1 | 2,109 | **897** | **42.53** | 112 | 157 | 20 |
| KC2 | 522 | 147 | 28.16 | 63 | 27 | 6 |
| PC1 | 1,109 | 155 | 13.98 | 31 | 84 | 6 |

Decomposing every row:

| Dataset | Unique feature vector | Repeated, labels agree | Repeated, labels conflict |
|---|---:|---:|---:|
| CM1 | 423 | 80 | 2 |
| JM1 | 8,155 | 1,841 | 889 |
| KC1 | 1,015 | 841 | 253 |
| KC2 | 336 | 68 | 118 |
| PC1 | 858 | 238 | 13 |

**[O] Duplication is concentrated in small modules.** Median `loc` overall versus
median `loc` among rows in a repeated group:

| Dataset | Median loc (all rows) | Median loc (duplicated rows) | Median loc (conflicting rows) |
|---|---:|---:|---:|
| CM1 | 19 | 7 | 7 |
| JM1 | 23 | 7 | 4 |
| KC1 | 9 | 4 | 4 |
| KC2 | 13 | 4 | 4 |
| PC1 | 13 | 6 | 22 |

**[D]** This is the single most important interpretive finding of Phase 3. The
duplication is very unlikely to be a transcription fault. Twenty-one size and
complexity metrics simply cannot distinguish two different four-line modules:
both have `loc=4`, `v(g)=1`, one branch, and a handful of operators. The
duplicates are the **metric suite saturating at the low end of its range**, and
two genuinely distinct modules can legitimately produce byte-identical rows.

**[D]** The consequence for validation is nonetheless real. Under a random
train/test split an exact duplicate can be assigned to both partitions, so part
of any reported test score measures memorisation rather than generalisation. KC1
is the most exposed dataset (42.53 %), followed by KC2 (28.16 %).

## 4. Conflicting labels

`reports/tables/conflict_analysis.csv` · `reports/eda/conflicts_<DATASET>.csv`

| Dataset | Conflict groups | Rows involved | % of rows | Group sizes (min / median / max) |
|---|---:|---:|---:|---|
| CM1 | 1 | 2 | 0.40 | 2 / 2 / 2 |
| JM1 | 88 | 889 | 8.17 | 2 / 3 / **173** |
| KC1 | 20 | 253 | 12.00 | 2 / 5 / 73 |
| KC2 | 6 | 118 | **22.61** | 5 / 11 / 63 |
| PC1 | 6 | 13 | 1.17 | 2 / 2 / 5 |

**[O]** The largest conflict groups are all tiny modules. JM1's largest group has
173 rows at `loc=4, v(g)=1`, of which 1 is labelled defective and 172 are not.
KC1's largest has 73 rows (2 defective), KC2's has 63 (2 defective).

**[D]** These rows are unlearnable by any deterministic classifier: identical
inputs, different targets. They impose a ceiling on achievable accuracy that no
model or hyperparameter can cross. **[D]** They also mean the labels are not a
pure function of the features — the defect status of a four-line module depends
on something these 21 metrics do not record.

**Which way would a majority vote fall?** Reported as a diagnostic only; no
conflict has been resolved, and no label has been chosen.

| Dataset | Groups | Majority defective | Majority non-defective | **Tied** |
|---|---:|---:|---:|---:|
| CM1 | 1 | 0 | 0 | **1** |
| JM1 | 88 | 6 | 50 | **32** |
| KC1 | 20 | 1 | 13 | **6** |
| KC2 | 6 | 0 | 6 | 0 |
| PC1 | 6 | 0 | 1 | **5** |

**[D]** A majority-vote resolution rule would be *arbitrary* in 44 of the 121
groups (36 %), where the vote is tied and the outcome would be decided entirely
by an implementation detail of the tie-break. That is an argument against
majority-vote resolution, not for it.

## 5. Near-duplicate analysis

`reports/tables/near_duplicate_analysis.csv` · `reports/figures/near_duplicate_curves.png`

**Method.** Exact duplicates removed first, so this measures similarity *beyond*
exact repetition. Rows with missing values excluded (5 rows in JM1). Features
robustly scaled by median and IQR so that a single large-valued metric such as
Halstead effort cannot dominate. For each row, the exact (brute-force) Euclidean
distance to its nearest *other* row. Deterministic; no randomness.

| Dataset | Rows analysed | Median NN distance | ≤ 0.01 | ≤ 0.10 | ≤ 0.50 | Label disagreement at ≤ 0.10 |
|---|---:|---:|---:|---:|---:|---:|
| CM1 | 456 | 0.738 | 0.44 % | 5.26 % | 37.06 % | 8.33 % |
| JM1 | 8,907 | 0.443 | 1.98 % | 11.61 % | 54.27 % | 30.85 % |
| KC1 | 1,212 | 0.402 | 3.30 % | 18.48 % | 56.77 % | 28.12 % |
| KC2 | 375 | 0.607 | 3.20 % | 12.27 % | 41.33 % | 36.96 % |
| PC1 | 954 | 0.646 | 1.26 % | 4.82 % | 40.99 % | 26.09 % |

**[O]** The problem does not end with exact duplicates. Between 37 % and 57 % of
already-deduplicated rows lie within half an interquartile range of another row.
**[D]** So de-duplication would reduce but not eliminate the train/test
contamination risk: near-identical rows would still straddle the split.

**[O]** Label disagreement among very close pairs is high — 26–37 % at distance
≤ 0.10 for JM1, KC1, KC2 and PC1. **[D]** The label noise is therefore not
confined to the exactly-tied conflict groups; it extends into the neighbourhood
around them.

> **Methodological note.** An earlier version of this analysis reported label
> disagreement of exactly 50.00 % for all five datasets. That was an artefact,
> not a finding: when a row has an exact twin both sit at distance 0, and
> scikit-learn returns tied neighbours in index order, so for the higher-indexed
> member of each pair the "nearest neighbour" was the row itself, compared with
> its own label. The helper `nearest_other_neighbour` now selects the first
> neighbour whose index differs from the row's own, and
> `tests/test_eda.py::test_nearest_other_neighbour_never_returns_the_row_itself`
> guards it. The corrected figure at distance 0 is 100 %, which is what the
> definition of a conflict group requires.

## 6. Missing values

`reports/tables/missing_value_analysis.csv` · `reports/figures/missing_value_pattern.png`

**[O]** Only JM1 is affected: 25 cells, being **5 rows each missing the same 5
columns** (`uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount`) —
0.046 % of rows. No other dataset has a single missing value.

| Row index | Label | loc | v(g) | n | v |
|---:|---:|---:|---:|---:|---:|
| 143 | 1 | 49 | 4 | 185 | 1097.19 |
| 358 | 1 | 27 | 5 | 79 | 417.55 |
| 1598 | 1 | 76 | 18 | 275 | 1650.00 |
| 4214 | 0 | 6 | 1 | 15 | 51.89 |
| 8279 | 0 | 9 | 13 | 0 | 0.00 |

**[D]** The missingness is **systematic, not scattered**: it is exactly the
operator/operand counting group plus `branchCount`, suggesting one measurement
sub-routine failed for these five modules while the rest of the row populated
normally. **[D]** It is not obviously ignorable — 3 of the 5 rows are defective
(60 %, against a 19.35 % base rate) — but with n = 5 that ratio carries almost no
statistical weight and should not be over-read. **[O]** Row 8279 is separately
odd: `loc=9` and `v(g)=13`, yet `n=0` and `v=0`.

## 7. Feature distributions, skewness and outliers

`reports/tables/feature_summary.csv`, `skewness_outliers.csv` ·
`reports/figures/feature_distributions_*.png`, `boxplots_by_dataset.png`,
`class_conditional_*.png`, `skewness_and_outliers.png`

**[O] Every one of the 21 metrics is right-skewed in every dataset** — 105
dataset × feature combinations, not one of them negative.

| Dataset | Min skew | Median skew | Max skew | Outlier rate (min / median / max %) |
|---|---:|---:|---:|---|
| CM1 | 1.66 | 4.60 | 11.32 | 3.17 / 10.10 / 22.57 |
| JM1 | 1.92 | 13.65 | **46.21** | 0.84 / 9.15 / 14.51 |
| KC1 | 1.14 | 3.74 | 8.79 | 0.95 / 10.05 / 23.28 |
| KC2 | 1.05 | 10.08 | 16.79 | 0.38 / 8.62 / 18.77 |
| PC1 | 2.17 | 7.43 | 18.55 | 3.16 / 9.29 / 14.70 |

**[O]** Mean/median divergence is extreme for the Halstead derived measures: KC2
`t` has mean 1094.81 against median 34.09 (32× ), KC2 `e` 30×, KC1 `e` 24×.

**[O] Zero inflation** (≥ 50 % zeros): `lOCodeAndComment` in JM1 (87.97 %), KC1
(93.98 %), KC2 (86.59 %), PC1 (74.39 %); `lOComment` in JM1, KC1, KC2, PC1
(53.92–76.72 %); `lOBlank` in KC1 (57.80 %). CM1 has none.

**[D]** Outlier rates of 9–10 % at the median feature are what a 1.5 × IQR fence
produces on a heavily right-skewed count distribution — this is the fence
behaving as designed, not evidence of 10 % corrupt data. A large, genuinely
complex module *is* an extreme observation and a valid one. **Nothing has been
trimmed, winsorised or log-transformed.** Note also that the tree-based models in
this study (decision tree, random forest, gradient boosting, XGBoost,
HistGradientBoosting) are invariant to monotone transformations, so any
transformation decision affects only logistic regression, SVM and k-NN.

## 8. Correlation structure

`reports/tables/correlation_summary.csv`, `feature_redundancy.csv` ·
`reports/figures/correlation_heatmap_*.png`, `correlation_consistency.png`

**Measure and justification.** Spearman is primary. Every metric is strongly
right-skewed (§7) and several pairs are related monotonically but non-linearly
*by construction* — Halstead effort is volume × difficulty, and time is effort/18.
Pearson measures linear association only and is pulled around by the extreme
values these distributions contain, so it understates genuine dependence.
Spearman is also invariant to any monotone transformation, so these results
remain valid whatever Phase 4 decides about transforming features. Pearson is
computed alongside and written to the same table.

**[O]** 222 of 1,050 pair-observations reach |ρ| ≥ 0.95 (210 pairs × 5 datasets).
Per dataset: CM1 44, JM1 36, KC1 46, KC2 57, PC1 39. Of 64 distinct pairs flagged
at least once, **27 are flagged in all five datasets** and only 8 in exactly one.

| Pair | Mean Spearman ρ | Relationship |
|---|---:|---|
| `e` – `t` | 0.9997 | `t = e / 18` by definition |
| `n` – `v` | 0.9994 | volume is a function of length |
| `v(g)` – `branchCount` | 0.9957 | cyclomatic complexity counts branches |
| `n` – `total_Op` | 0.9930 | length = operators + operands |
| `v` – `total_Op` | 0.9926 | |

**[O]** Spearman and Pearson diverge most where the relationship is monotone but
strongly non-linear: CM1 `l`–`t` is ρ = −0.896 but r = −0.201 (gap 0.695);
similarly PC1 `l`–`t`, JM1 `i`–`e`, KC2 `l`–`t`.

**[D]** The redundancy is a stable property of the metric suite, not an artefact
of one project — 27 pairs behave identically across five unrelated codebases. It
is expected, since several metrics are deterministic functions of the same
operator and operand counts. **[D]** It gives RQ6 (feature selection) a concrete
hypothesis: a substantially smaller feature set should be attainable at little
predictive cost. **No feature has been removed** — selection is Phase 8 and must
be fitted inside training folds.

**[O]** No constant feature, no near-zero-variance feature, and no duplicate
column in any primary dataset.

## 9. Integrity violations

`reports/tables/integrity_analysis.csv` · `reports/figures/integrity_violations.png`

### 9.1 Halstead length identity (`n` should equal `total_Op + total_Opnd`)

| Dataset | Violations | % rows | Median abs. discrepancy | Max | % with abs ≤ 1 | Positive / negative |
|---|---:|---:|---:|---:|---:|---|
| CM1 | **0** | 0.000 | — | — | — | — |
| JM1 | 141 | 1.295 | 3.00 | **482** | 21.99 | 11 / 130 |
| KC1 | 2 | 0.095 | 1.05 | 1.1 | 50.00 | 0 / 2 |
| KC2 | 35 | 6.705 | 22.00 | 254 | 5.71 | 16 / 19 |
| PC1 | 2 | 0.180 | 1.05 | 1.1 | 50.00 | 0 / 2 |

**[D] The violations split into two clearly different phenomena.**

- **KC1 and PC1: rounding.** Two rows each, discrepancies of −1 and −1.1. Fewer
  than 0.2 % of rows are affected and fractional `n` values occur in 0.047 % and
  0.090 % of rows respectively. Consistent with a recording convention; no reason
  to distrust these datasets.
- **JM1 and KC2: substantive.** JM1's median absolute discrepancy is 3 with a
  maximum of 482, and only 22 % of violations are within ±1. KC2's median is 22
  with a maximum of 254, and only 5.7 % are within ±1. These are **not**
  attributable to rounding. The most common JM1 values (−1 ×29, −2 ×29, −3 ×20,
  −7 ×9, −4 ×8) are small negative integers with a long tail, and 130 of 141 are
  negative, i.e. `n` is systematically *under* the operator + operand total.

**[D]** CM1 — the only dataset sourced from the NASA MDP lineage rather than
PROMISE — has zero violations. That is consistent with the two lineages having
been processed differently, but with one dataset it is an observation, not a
demonstration. It should not be over-interpreted.

**[O]** No dataset contains a negative metric value, a cyclomatic complexity
below 1, a unique-operator count exceeding its total, or a unique-operand count
exceeding its total.

### 9.2 PC1's `loc = 0` rows

**[O]** 48 rows (4.33 % of PC1). Their profile:

| Property | Value |
|---|---|
| Rows with *all* metrics zero | 0 |
| Distinct rows among the 48 | **6** |
| Defect rate among them | **0.00 %** (vs 6.94 % overall) |
| Median `lOCode`, `lOComment`, `lOBlank` | 0, 0, 0 |
| Median `v(g)`, `branchCount` | 1, 1 |
| Median `n`, `v`, `uniq_Op` | 2, 2.0, 2 |
| Max `v` among them | 39.86 |

**[D]** Every line count is zero, while `v(g)` and `branchCount` sit at 1 — the
minimum attainable value for any connected control-flow graph, not a measurement.
These read as **empty or stub module records** carrying floor values, rather than
as corrupted measurements of real modules. Three further facts support treating
them as a distinct sub-population: only 6 distinct patterns underlie all 48 rows,
none is labelled defective, and at least one has `v` up to 39.86, so they are not
uniformly trivial. **They have not been removed.**

## 10. Raw vs D′′ (cleaned) comparison

`reports/tables/raw_vs_d2_comparison.csv`, `raw_vs_d2_features.csv` ·
`reports/figures/raw_vs_d2_comparison.png`

KC2 has no D′′ counterpart — it was never part of the NASA MDP release.

| Dataset | Rows | → | % removed | Defect % | → | Change | Imbalance | → | Majority acc. | → |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CM1 | 505 | 327 | 35.25 | 9.50 | 12.84 | +3.34 pp | 9.52 | 6.79 | 90.50 | 87.16 |
| JM1 | 10,885 | 7,720 | 29.08 | 19.35 | 20.88 | +1.53 pp | 4.17 | 3.79 | 80.65 | 79.12 |
| KC1 | 2,109 | 1,162 | **44.90** | 15.46 | **25.30** | **+9.84 pp** | 5.47 | 2.95 | 84.54 | 74.70 |
| PC1 | 1,109 | 679 | 38.77 | 6.94 | 8.10 | +1.16 pp | 13.40 | 11.35 | 93.06 | 91.90 |

**[O] The cleaning does not merely remove rows — it shifts the population toward
larger modules.**

| Dataset | Median `loc` raw → D′′ | Mean `loc` raw → D′′ |
|---|---|---|
| CM1 | 19 → 28 | 33.5 → 46.8 |
| JM1 | 23 → 26 | 42.0 → 46.5 |
| KC1 | **9 → 20** | 20.4 → 32.3 |
| PC1 | 13 → 19 | 23.4 → 31.3 |

**[O]** The largest median shifts are all in KC1: effort `e` 213.97 → 1600.17
(+648 %), time `t` 11.89 → 88.90 (+648 %), volume `v` 57.06 → 197.28 (+246 %),
`branchCount` 1 → 3 (+200 %), `lOCode` 5 → 14 (+180 %). Skewness falls
correspondingly (KC1 `e` 7.70 → 5.85).

**[D]** This follows directly from §3: because duplication is concentrated in
small modules, removing duplicates removes small modules preferentially. The
cleaned KC1 is not "KC1 with the errors taken out" — it is **a dataset about
larger modules**, whose median module is more than twice the size. Its higher
defect rate (25.30 %) is a consequence of that shift, since larger modules are
more likely to contain a defect, not evidence that the cleaning uncovered
previously hidden defects.

**[D]** Therefore: D′′ is internally cleaner (0 duplicates, 0 conflicts) *and*
describes a different population. Neither variant is unconditionally "better".
Results on the two are not directly comparable, and any comparison must say which
population it refers to.

> **Caveat on these row counts.** JM1, KC1 and PC1 in the primary set come from
> the PROMISE/OpenML lineage, while the D′′ variants derive from the NASA MDP
> originals, which Phase 2 measured as having 2–7 fewer rows (JM1 10,878 vs
> 10,885; KC1 2,107 vs 2,109; PC1 1,107 vs 1,109). The "% removed" figures
> therefore overstate the cleaning's effect by roughly 0.06–0.2 percentage
> points. CM1 is unaffected, being MDP-sourced in both columns.

## 11. Threats to validity identified in Phase 3

1. **Optimistic validation from duplicate leakage.** Exact duplicates spanning a
   random train/test split cause part of the test score to measure memorisation.
   Severity is proportional to duplicate rate: KC1 (42.53 %) ≫ KC2 (28.16 %) >
   JM1 (18.13 %) > PC1 (13.98 %) > CM1 (9.70 %).
2. **An accuracy ceiling from contradictory labels.** 121 conflict groups across
   the five datasets, covering 22.61 % of KC2's rows and 12.00 % of KC1's.
3. **Residual near-duplicate contamination.** Even after de-duplication, 37–57 %
   of rows lie within 0.5 robust-scaled units of another row, with 26–37 % label
   disagreement among the closest pairs.
4. **Population shift as a side effect of cleaning.** Any de-duplication policy
   preferentially removes small modules and changes what the model is a model
   *of* (§10). This affects the external validity of every result computed on the
   cleaned data.
5. **Cross-project comparability (RQ5).** The five datasets differ in defect rate
   (6.94 %–20.50 %), in size (505–10,885 rows), and in module-size distribution.
   A model transferring poorly between projects may be responding to any of
   these, not to genuine project differences.
6. **Metric-suite saturation at small module sizes.** The 21 metrics cannot
   distinguish small modules from one another. Whatever determines the defect
   status of a four-line module, these features do not record it — a ceiling on
   RQ1 that no algorithm can lift.
7. **Systematic missingness in JM1.** Five rows lose an entire measurement group;
   they are too few to matter statistically but must be handled explicitly rather
   than silently dropped by an estimator.

## 12. Leakage boundary: what Phase 3 permits and Phase 4 forbids

The statistics in this report were computed over whole datasets. That is correct
for *exploratory* analysis, whose purpose is to describe the data we hold, and it
has been used only to decide **which options are worth considering**.

It is **not** a licence for Phase 4. From Phase 4 onward:

- imputation, scaling, resampling (SMOTE and all variants) and feature selection
  must be fitted **inside the training folds** of the cross-validation procedure,
  via `imblearn.pipeline.Pipeline`, never on the full dataset;
- the held-out test set stays untouched until final evaluation;
- no preprocessing choice may be made by comparing test-set performance;
- de-duplication, if adopted, is a decision about *which population is being
  studied* and must be applied identically to train and test partitions and
  declared in advance — it is not a fold-level transformation.

## 13. Decisions that must be frozen before Phase 4

Presented with evidence and options in
[`phase3_preprocessing_recommendation.md`](phase3_preprocessing_recommendation.md).
All require researcher approval; none has been taken.

| # | Decision | Status |
|---|---|---|
| 1 | Duplicate policy (keep all / drop exact / drop exact + conflicts) | **open** |
| 2 | Conflicting-label policy | **open** |
| 3 | Whether the D′′ variants form a sensitivity analysis or the primary analysis | **open** |
| 4 | JM1's 5 missing rows: impute, drop, or use NaN-native models | **open** |
| 5 | PC1's 48 `loc = 0` rows: retain, flag, or exclude | **open** |
| 6 | Whether to transform skewed features for the scale-sensitive models | **open** |
| 7 | Whether KC1 results are reported with an explicit contamination caveat | **open** |

---

## Appendix: generated artefacts

**Tables** (`reports/tables/`): `dataset_overview_eda.csv`, `class_balance.csv`,
`feature_summary.csv`, `skewness_outliers.csv`, `duplicate_analysis.csv`,
`conflict_analysis.csv`, `near_duplicate_analysis.csv`, `correlation_summary.csv`,
`feature_redundancy.csv`, `integrity_analysis.csv`, `missing_value_analysis.csv`,
`raw_vs_d2_comparison.csv`, `raw_vs_d2_features.csv`

**Per-dataset conflict detail** (`reports/eda/`): `conflicts_CM1.csv`,
`conflicts_JM1.csv`, `conflicts_KC1.csv`, `conflicts_KC2.csv`, `conflicts_PC1.csv`

**Figures** (`reports/figures/`, 24 files): `class_distribution.png`,
`duplicate_structure.png`, `near_duplicate_curves.png`, `boxplots_by_dataset.png`,
`skewness_and_outliers.png`, `correlation_consistency.png`,
`integrity_violations.png`, `missing_value_pattern.png`,
`raw_vs_d2_comparison.png`, plus `feature_distributions_*`,
`class_conditional_*` and `correlation_heatmap_*` for each of the five primary
datasets.

**Logs** (`reports/logs/`): one per script, forming the audit trail for every
number quoted above.
