# Phase 3 — Preprocessing Decision Support

**This document does not decide anything.** It sets out the options, the evidence
for and against each, and a recommendation that **requires researcher approval
before Phase 4 begins**. No preprocessing has been applied; `data/raw/` is
unchanged and checksum-verified.

Evidence base: [`phase3_eda_report.md`](phase3_eda_report.md) and the tables in
`reports/tables/`.

---

## Decision 1 — Duplicate policy

### The evidence

| Dataset | Rows | Exact duplicates | Conflict rows | Median `loc` (all) | Median `loc` (duplicated) |
|---|---:|---:|---:|---:|---:|
| CM1 | 505 | 49 (9.70 %) | 2 | 19 | 7 |
| JM1 | 10,885 | 1,973 (18.13 %) | 889 | 23 | 7 |
| KC1 | 2,109 | 897 (**42.53 %**) | 253 | 9 | 4 |
| KC2 | 522 | 147 (28.16 %) | 118 | 13 | 4 |
| PC1 | 1,109 | 155 (13.98 %) | 13 | 13 | 6 |

Two findings drive this decision:

1. **Duplication is concentrated in small modules.** The duplicated rows have
   roughly half to a third the median `loc` of the dataset as a whole. Twenty-one
   size and complexity metrics cannot distinguish two different four-line
   modules, so identical rows are largely the metric suite saturating, not a
   transcription fault. **Two genuinely distinct modules can legitimately produce
   identical rows.**
2. **De-duplication is therefore not a neutral clean-up.** It removes small
   modules preferentially, and so changes the population being modelled. In the
   published D′′ cleaning, KC1's median `loc` rises from 9 to 20 and its defect
   rate from 15.46 % to 25.30 %.

### The options

#### Option A — Keep all rows

| | |
|---|---|
| **Sample size** | Unchanged: 505 / 10,885 / 2,109 / 522 / 1,109 |
| **Class balance** | Unchanged: 9.50 / 19.35 / 15.46 / 20.50 / 6.94 % |
| **Advantages** | Matches the great majority of published work on these datasets, so results are directly comparable. Preserves the real population, including the fact that small modules are numerous — which is true of real software. No researcher judgement is imposed on the data. |
| **Disadvantages** | Test scores are optimistically biased wherever a duplicate straddles the split. On KC1, up to 42.53 % of rows have an identical twin somewhere in the data. |
| **Risk of optimistic validation** | **High**, and unevenly distributed across datasets — which contaminates the cross-dataset comparison at the heart of RQ2, not just individual scores. |
| **Risk of changing the population** | **None.** |

#### Option B — Remove exact duplicates only

| | |
|---|---|
| **Sample size** | 456 (−9.70 %) / 8,912 (−18.13 %) / 1,212 (−42.53 %) / 375 (−28.16 %) / 954 (−13.98 %) |
| **Class balance** | 10.31 / 22.52 / 25.99 / 28.00 / 7.34 % |
| **Advantages** | Removes the clearest leakage channel. Every retained row is a distinct observation. Simple to state and to reproduce. |
| **Disadvantages** | Costs 42.53 % of KC1 and 28.16 % of KC2. Shifts the population toward larger modules. Leaves conflict groups in place (a conflict group survives as two contradictory rows). Departs from most published baselines. |
| **Risk of optimistic validation** | **Reduced but not eliminated** — 37–57 % of the remaining rows still lie within 0.5 robust-scaled units of another row, with 26–37 % label disagreement among the closest pairs. |
| **Risk of changing the population** | **Moderate to high**, greatest for KC1. |

#### Option C — Remove exact duplicates *and* all conflicting-label groups

| | |
|---|---|
| **Sample size** | 454 (−10.10 %) / 8,736 (−19.74 %) / 1,172 (−44.43 %) / 363 (−30.46 %) / 942 (−15.06 %) |
| **Class balance** | 10.13 / 21.97 / 25.17 / 27.27 / 6.79 % |
| **Advantages** | Everything Option B offers, plus removal of rows that are unlearnable in principle. Lifts the accuracy ceiling imposed by contradictory labels. |
| **Disadvantages** | Discards genuine observations because *we* cannot model them — a form of selection on the difficulty of the target. Removes the hardest cases and will make every model look better without any model being better. Costs a further 1.9 pp of JM1 and 2.3 pp of KC2 beyond Option B. |
| **Risk of optimistic validation** | **Lowest of the four on paper**, but this is partly illusory: removing the unpredictable rows raises measured performance without improving predictive ability. |
| **Risk of changing the population** | **Highest.** The retained population excludes precisely the modules whose defect status the metrics cannot determine. |

#### Option D — Keep all rows as primary; report B as a pre-registered sensitivity analysis

Run the full experimental protocol twice: once on the unmodified data (headline
results, comparable with the literature) and once on the exact-duplicate-removed
data (leakage-controlled results). Report both. Where they disagree, the
disagreement is itself a finding.

| | |
|---|---|
| **Sample size** | Both: unchanged for the primary, Option B's counts for the sensitivity run |
| **Advantages** | Answers the question the study actually raises — *how much does duplication inflate reported performance?* — instead of picking a side. Preserves comparability with published work while demonstrating the bias quantitatively. KC1 becomes a natural experiment: 42.53 % duplication against CM1's 9.70 %. Directly strengthens RQ1 and RQ3, and gives the Limitations section evidence rather than caveats. |
| **Disadvantages** | Roughly doubles experiment runtime and results-table size. Requires disciplined reporting so the two runs are never conflated. Both policies must be fixed **now**, in advance, so neither can be chosen after seeing which flatters the models. |
| **Risk of optimistic validation** | **Measured rather than assumed** — the gap between the two runs *is* the estimate of the bias. |
| **Risk of changing the population** | Explicit and quantified: §10 of the EDA report already documents the shift. |

### Recommendation — Option D

**Rationale.** The evidence does not support treating duplicates as errors: they
are concentrated in small modules and are consistent with the metric suite being
unable to separate them. Deleting them would therefore be a substantive claim
about the data that the evidence does not license. But keeping them silently
would leave every KC1 number inflated by an unknown amount.

Option D refuses that dilemma. It costs compute, not validity, and converts the
project's biggest threat to validity into a measured quantity — which is a
stronger contribution than either single-policy alternative. It also protects
against the specific failure this project is trying to avoid: choosing a
preprocessing policy after seeing which one produces better numbers.

**If compute or scope is a concern**, the fallback is Option A with a prominent,
quantified caveat on KC1 and KC2 — not Option C, which is the least defensible of
the four because it selects the data on the difficulty of the target.

**Conditions attached to the recommendation.**

- Both policies are declared before any model is fitted, in `src/sdp/config.py`.
- De-duplication, where applied, happens **before** the train/test split and is
  applied identically to both partitions. It is a decision about which population
  is under study, not a fold-level transformation, and must never be fitted
  inside cross-validation.
- The results table gains a `duplicate_policy` column so no row is ambiguous.
- Cross-project experiments (RQ5) use one policy for both source and target;
  mixing policies across a transfer pair would confound the comparison.

---

## Decision 2 — Conflicting-label policy

**Evidence.** 121 conflict groups across the five datasets, covering 22.61 % of
KC2's rows and 12.00 % of KC1's. A majority-vote rule would be **tied in 44 of
the 121 groups (36 %)**, so the outcome would be decided by an arbitrary
tie-break.

| Option | Effect | Assessment |
|---|---|---|
| **Keep them** | Accuracy ceiling remains; models are penalised for something no model can get right | Honest; the ceiling is a property of the data and should be reported, not engineered away |
| **Remove the groups** | Option C above | Selects on target difficulty; flatters every model |
| **Resolve by majority label** | Arbitrary in 36 % of groups | **Not recommended.** Fabricates labels the data does not support |
| **Resolve toward defective** | Inflates the positive class using invented labels | **Not recommended** |

**Recommendation:** keep them, and report the implied ceiling as a documented
limitation. Under Option D they are removed in neither the primary nor the
sensitivity run, so the study never depends on a resolution rule. *(A researcher
who prefers Option C above would be electing to remove them; the two decisions
are linked.)*

---

## Decision 3 — Status of the D′′ cleaned variants

**Evidence (§10 of the EDA report).** D′′ removes 29–45 % of rows, eliminates all
duplicates and conflicts, and **shifts the population toward larger modules** —
KC1's median `loc` goes 9 → 20, its median Halstead effort 213.97 → 1600.17
(+648 %), and its defect rate 15.46 % → 25.30 %.

**Recommendation: sensitivity analysis, not the primary.** Two reasons. First,
KC2 has no D′′ counterpart, so a D′′-primary study covers four datasets, not the
five requested. Second, the cleaned data describes a materially different
population, and its higher defect rate is a consequence of dropping small modules
rather than evidence that more defects were found.

The D′′ variants are already downloaded, checksummed and loadable, so this costs
nothing to keep available. **Do not describe D′′ as "better data"** — describe it
as *internally consistent data about larger modules*.

---

## Decision 4 — JM1's five rows with missing values

**Evidence.** 5 rows (0.046 %), each missing exactly the same five columns
(`uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount`). Systematic,
not scattered. Three of the five are defective, against a 19.35 % base rate — a
ratio with essentially no statistical weight at n = 5.

| Option | Assessment |
|---|---|
| **Median imputation inside the pipeline** | Standard, cheap, and fitted on training folds only via `SimpleImputer` inside `imblearn.pipeline.Pipeline`. Affects 0.046 % of rows |
| **Drop the 5 rows** | Also defensible at this scale, but discards 3 defective modules from a minority class we are trying to detect |
| **NaN-native models only** | HistGradientBoosting and XGBoost handle NaN natively, but logistic regression, SVM and k-NN do not, so a common preprocessing path is still required |

**Recommendation: impute within the pipeline**, fitted on training folds only.
The choice cannot materially affect any result at this scale; what matters is
that it is explicit and leak-free. Record it in the model metadata.

---

## Decision 5 — PC1's 48 `loc = 0` rows

**Evidence.** 4.33 % of PC1. All line counts are zero; `v(g)` and `branchCount`
sit at 1 — the minimum attainable for any connected control-flow graph, not a
measurement. Only 6 distinct patterns underlie all 48 rows. **None is labelled
defective**, against a 6.94 % base rate.

**Recommendation: retain, and document.** They are internally consistent as
*empty or stub module records*, not as corrupted measurements. Removing them
would drop 4.33 % of the dataset on a definitional argument while also removing
48 confirmed non-defective examples from an already severely imbalanced dataset.

Two caveats to state in the report: they are one reason PC1's duplicate rate is
non-trivial, and their uniform non-defective labelling means a model may learn
"all-zero line counts ⇒ non-defective", which is a property of this recording
convention rather than a fact about software. Worth revisiting at Phase 10
(explainability) if `loc` or the line-count metrics dominate PC1's attributions.

---

## Decision 6 — Transformation of skewed features

**Evidence.** All 105 dataset × feature combinations are right-skewed
(1.05–46.21). Mean/median ratios reach 32× (KC2 `t`). Four line-count metrics are
zero-inflated above 50 %.

**Recommendation: no global transformation; make it model-specific and
pipeline-internal.**

- **Tree-based models** (decision tree, random forest, gradient boosting, XGBoost,
  HistGradientBoosting) are invariant to monotone transformations. Transforming
  for them adds nothing and costs interpretability.
- **Scale-sensitive models** (logistic regression, SVM, k-NN) need scaling.
  `StandardScaler` is a poor fit given this skew; `RobustScaler` or
  `QuantileTransformer` are better motivated. Because zeros are frequent, a
  `log1p` transform is preferable to `log`.
- Whichever is chosen, it is a **pipeline step fitted on training folds only** —
  never a transformation of the stored dataset. This is what keeps the choice
  leak-free and lets Phase 7 tune it as a hyperparameter if desired.

---

## Decision 7 — Reporting caveat for KC1 (and KC2)

**Recommendation:** wherever a per-dataset result for KC1 or KC2 is reported,
state the duplicate rate beside it (42.53 % and 28.16 %). Under Option D the gap
between the primary and sensitivity runs supplies the quantitative form of the
caveat. Without such a caveat, a strong KC1 result would be uninterpretable.

---

## Summary of recommendations

| # | Decision | Recommendation | Requires approval |
|---|---|---|---|
| 1 | Duplicate policy | **Option D** — keep-all primary + exact-dedup sensitivity, both pre-declared | ☐ |
| 2 | Conflicting labels | Keep; report the accuracy ceiling as a limitation | ☐ |
| 3 | D′′ variants | Sensitivity analysis, not primary | ☐ |
| 4 | JM1 missing values | Impute inside the pipeline, training folds only | ☐ |
| 5 | PC1 `loc = 0` rows | Retain and document; revisit at Phase 10 | ☐ |
| 6 | Skew / scaling | Model-specific, pipeline-internal; no dataset-level transform | ☐ |
| 7 | KC1/KC2 reporting | Always report the duplicate rate alongside the result | ☐ |

**Nothing in this table has been implemented.** Phase 4 begins only once these
are approved, amended or rejected. Whichever way each is settled, the decision
and its rationale are to be recorded in `src/sdp/config.py` and in the research
report's methodology section, so that a reader can see what was chosen, when, and
on what evidence — and can verify that no choice was made after seeing test
performance.
