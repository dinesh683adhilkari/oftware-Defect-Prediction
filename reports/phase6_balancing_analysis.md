# Phase 6 — Class Balancing: Effects, Inference and SMOTE Feasibility

**Research question addressed:** RQ3 — *does correcting class imbalance improve
defect prediction, and if so, where?*

**Status:** analysis complete. No model was trained in this phase's analysis
step; every number below is computed from out-of-fold predictions the Phase 6
grid already produced. The sealed test set has not been touched.

---

## 1. Purpose

Phase 5 established how nine models rank modules on five NASA/PROMISE datasets
under two duplicate policies, with thresholds chosen inside a nested
cross-validation. Every one of those configurations trained on the data as it
came, with prevalence between 6.99% and 28.00%.

Phase 6 asks whether that was a mistake. Three balancing strategies —
cost-sensitive learning (`class_weight`), naive minority duplication
(`random_oversample`) and synthetic minority interpolation (`smote`) — were run
across the same grid, against the same folds, with the same seed. This document
reports what changed.

The question is deliberately narrow. It is **not** "which configuration scores
highest", because the highest raw score is the thing an imbalanced,
duplicate-laden benchmark is most likely to produce by chance. It is: **for a
given dataset, policy and model, does adding a balancing strategy change the
ranking quality of that model, by an amount that survives paired resampling and
correction for the number of comparisons made?**

The answer, stated once here and supported below, is **no** — and in six cases
the change is a significant *deterioration*.

---

## 2. Frozen methodology (Decision 10)

Decision 10 was approved before the grid ran and has not been altered since.
The analysis in this document implements it without addition.

| Element | Frozen value |
|---|---|
| Strategies | `none`, `class_weight`, `random_oversample`, `smote` |
| Undersampling | Excluded (discards real observations from datasets where the minority class is already small) |
| `class_weight` mechanisms | `class_weight="balanced"` (5 models), `scale_pos_weight` (xgboost), balanced `sample_weight` (gradient_boosting) |
| `class_weight` not applicable | `knn`, `majority` — 20 cells, recorded as `not_applicable`, never imputed |
| Primary estimand | ΔAP = AP(strategy) − AP(`none`), paired on identical out-of-fold observations |
| Secondary estimand | ΔAP-lift = ΔAP / prevalence |
| Reference | `none`, always; strategies are never compared to each other |
| Comparison families | **10** = dataset × duplicate_policy |
| Comparisons per family | 27 nominal, **25 performed** (`class_weight` is undefined for two models) |
| Multiplicity correction | **Holm–Bonferroni within family, m = 25** |
| BH-FDR | **Not approved, not implemented** |
| Primary interval | **Cluster bootstrap** over feature-identical groups |
| Secondary interval | Module-level (instance) bootstrap |
| Resamples / level / seed | 2000 / 95% percentile / 42 |
| Practical-significance threshold | **None** — no literature value was found, and one was not invented |
| Threshold policies | Five operating policies, **not** five hypotheses; they do not enter the multiplicity count |
| Test set | Not evaluated. Phase 11 has not happened |

Two consequences of this design are worth stating plainly, because they bound
what the inference below can say:

- **Holm with m = 25 is strict.** A contrast needs a raw *p* below 0.002 to be
  rejected at its most conservative rank. This is the price of having
  pre-declared 25 comparisons per family, and it was accepted before the results
  were seen.
- **ΔAP-lift is a change of units, not a second piece of evidence.** Within a
  family the out-of-fold rows and labels are identical across strategies, so
  prevalence is constant and ΔAP-lift = ΔAP / prevalence *exactly*. The lift
  interval is the AP interval rescaled. It was not bootstrapped separately, and
  it cannot make a result significant that the AP interval does not.

---

## 3. Data and artefact integrity audit

Fifteen checks were run **before any statistic was computed**
(`scratchpad/phase6_audit.py`). All fifteen passed.

| # | Check | Result |
|---|---|---|
| 1 | `phase6_results.csv` has exactly 1800 rows | 1800 |
| 2 | 360-cell design (5 × 2 × 9 × 4) | 360 cells |
| 3 | 340 fitted + 20 not-applicable, zero failed | 340 / 20 / 0 |
| 4 | `class_weight` N/A only for `knn` and `majority` | confirmed |
| 5 | No test-set metrics evaluated | `test_evaluated` false throughout; all test columns NaN |
| 6 | Phase 5 OOF artefacts not corrupted | see below |
| 7 | Phase 6 OOF artefacts are balancing-specific | 340 files, 4 distinct names per cell, 0 missing |
| 8 | OOF row indices, labels and fold ids match `none` vs each strategy | 250 pairings, 0 mismatched |
| 9 | Every paired comparison uses the same observations | 250 pairings (expected 250) |
| 10 | Seed 42 throughout | results and manifest agree |
| 11 | 2000-resample bootstrap frozen | `BOOTSTRAP_N_RESAMPLES = 2000` |
| 12 | Cluster bootstrap uses the frozen feature-identical grouping | confirmed in source |
| 13 | Holm within dataset × duplicate_policy families only, m = 25 | confirmed in `policy.py` |
| 14 | No BH-FDR implemented | no such code exists |
| 15 | No practical-significance threshold | `None` |

### Check 6 in detail, and a correction to how it was first written

Check 6 initially failed, reporting nine OOF files as modified since the Phase 5
commit. The failure was in the check, not the data.

The `none` cells of Phase 6 legitimately rewrite the Phase 5 artefacts — `none`
keeps the original three-part filename by design, so the 90 Phase 5 files remain
readable without migration. All nine rewritten files were `random_forest`, whose
multithreaded fit does not fix its floating-point reduction order.

What matters is **numerical** equivalence, not byte identity, and that was
verified directly:

- `row_index`, `y_true` and `outer_fold` identical in every file;
- maximum absolute score difference **1.110 × 10⁻¹⁶** (one float64 ULP; three of
  the nine files differ by exactly zero);
- Phase 5's reported per-fold-mean AP recomputed from the current artefacts for
  all ten `random_forest` cells, reproducing the stored values to
  **5.551 × 10⁻¹⁷** — identical to twelve decimal places.

The check was rewritten to test numerical equivalence, with the reason recorded
in the code. **No Phase 5 result changes.**

### Two methodological issues found and fixed

**(a) The SMOTE feasibility audit was never wired into the grid.**

`src/sdp/smote_audit.py` was written and tested in the Phase 6 preflight, but was
**never wired into `scripts/06_run_balancing_experiments.py`**. The grid
therefore produced no feasibility artefact, and
`reports/tables/phase6_smote_feasibility.csv` did not exist.

This was repaired without re-running the grid. The sampler is a pure function of
(fold, seed, k), so replaying it reproduces exactly the synthetic observations
the grid trained on. `scripts/06_smote_feasibility_audit.py` rebuilds each
fold's pipeline through `build_pipeline` — the same call the grid made, with the
estimator dropped — and audits the result. No model is trained and no result
table is touched. Replay determinism is asserted as a regression test.

**(b) A regression test was destroying a grid artefact on every run.**

`test_a_balanced_run_does_not_touch_the_phase5_artefact`, added during the
Phase 6 preflight, called `run_configuration_nested(..., persist_oof=True)`
against the **real** `experiments/oof/` directory and then deleted the file it
had written, to tidy up. That path is not scratch space — it is the genuine
Phase 6 artefact for KC2 / primary / decision_tree / `smote`. Every full test-suite
run therefore overwrote and then deleted one of the 340 files the statistics are
computed from.

Detected by comparing the working tree against git after the suite ran (339
files instead of 340). Consequences, checked rather than assumed:

- **No result in this document is affected.** All 250 contrasts completed at
  22:16; the suite first ran at 23:30. The file was restored from git and
  verified to reproduce the grid's stored `cv_average_precision_mean` to
  5.55 × 10⁻¹⁷ and the pooled AP in `phase6_strategy_effects.csv` exactly.
- The test now redirects `OOF_DIR` to a pytest `tmp_path` for its whole
  duration, so it cannot reach the real directory at all.
- A second test, `test_the_suite_never_writes_into_the_real_oof_directory`,
  pins the artefact count at 340 so that any future test which persists
  out-of-fold predictions without redirecting the directory fails loudly
  instead of quietly eroding the evidence base.

---

## 4. Overall results

Effects are computed for all 340 fitted cells. The 20 `not_applicable` cells are
carried as `NaN` and are never imputed, averaged over, or silently dropped from a
denominator.

**ΔAP versus `none`, pooled over both tracks (340 − 90 `none` = 250 cells):**

| Strategy | n | mean ΔAP | median ΔAP | min | max | cells improved |
|---|---:|---:|---:|---:|---:|---:|
| `class_weight` | 70 | **−0.0076** | −0.0050 | −0.0858 | +0.0611 | 24 / 70 (34%) |
| `random_oversample` | 90 | **−0.0061** | −0.0033 | −0.0701 | +0.0638 | 28 / 90 (31%) |
| `smote` | 90 | **−0.0037** | −0.0006 | −0.0741 | +0.0585 | 35 / 90 (39%) |

**The same effects in lift units:**

| Strategy | mean ΔAP-lift | median ΔAP-lift |
|---|---:|---:|
| `class_weight` | −0.071 | −0.025 |
| `random_oversample` | −0.044 | −0.019 |
| `smote` | −0.030 | −0.003 |

All three strategies have a **negative** central tendency on both scales. All
three improve a minority of cells. The ordering is consistent — `smote` is least
harmful, `class_weight` most — but the spread within each strategy (roughly
−0.07 to +0.06) is an order of magnitude larger than the difference between
strategy means (0.004). **The choice of strategy matters far less than which
dataset and model it is applied to.**

`majority` returns ΔAP of exactly 0.0000 under both resampling strategies, as it
must: a constant predictor's ranking cannot change. This is a useful sanity
check on the whole pipeline and it passes.

*Figure:* `reports/figures/phase6_delta_ap_by_strategy.png`

---

## 5. Statistical inference

250 paired contrasts (each strategy against `none`, within each dataset ×
policy × model), each with a cluster bootstrap and a module bootstrap of 2000
resamples at seed 42, Holm-corrected within its family of 25.

| | Count |
|---|---:|
| Contrasts performed | **250** |
| Raw *p* < 0.05 (cluster) | **29** (11.6%) |
| — of which favour balancing | 7 |
| — of which favour `none` | 22 |
| **Holm-adjusted *p* < 0.05** | **6** (2.4%) |
| — of which favour balancing | **0** |
| — of which favour `none` | **6** |
| Cluster interval excludes zero | 29 |
| Module interval excludes zero | 29 |

The two interval types disagree on only 2 of 250 contrasts, both marginal
(JM1/xgboost/`random_oversample`, cluster *p* = 0.046 vs module *p* = 0.053;
KC2/random_forest/`random_oversample`, cluster *p* = 0.055 vs module
*p* = 0.025). Neither survives Holm under either scheme, so the primary/secondary
distinction does not change a single conclusion here.

### The six contrasts that survive Holm

| Dataset | Track | Model | Strategy | ΔAP | ΔAP-lift | 95% cluster CI | Holm *p* | Direction |
|---|---|---|---|---:|---:|---|---:|---|
| KC1 | primary | random_forest | `random_oversample` | **−0.0444** | −0.287 | [−0.0700, −0.0206] | < 0.001 | favours `none` |
| KC1 | primary | random_forest | `class_weight` | **−0.0400** | −0.258 | [−0.0621, −0.0192] | < 0.001 | favours `none` |
| JM1 | primary | knn | `random_oversample` | **−0.0227** | −0.118 | [−0.0363, −0.0091] | < 0.001 | favours `none` |
| JM1 | primary | random_forest | `random_oversample` | **−0.0213** | −0.110 | [−0.0317, −0.0109] | < 0.001 | favours `none` |
| JM1 | sensitivity | random_forest | `random_oversample` | **−0.0197** | −0.088 | [−0.0269, −0.0121] | < 0.001 | favours `none` |
| JM1 | sensitivity | random_forest | `class_weight` | **−0.0138** | −0.061 | [−0.0197, −0.0074] | < 0.001 | favours `none` |

**All six favour `none`. Not one contrast in 250 shows a Holm-significant
benefit from balancing.**

**On the reported *p*-values.** These six have a bootstrap *p* of exactly 0.000,
meaning no resample out of 2000 crossed zero. That is the **resolution floor of
the procedure, not an infinitely small *p*-value**: with 2000 resamples the
smallest non-zero attainable two-sided value is 0.001, so these are reported
throughout as *p* < 0.001 and never as *p* = 0.

### Where the significance concentrates

| Family | raw *p* < 0.05 | Holm *p* < 0.05 |
|---|---:|---:|
| JM1 primary | 9 | 2 |
| JM1 sensitivity | 4 | 2 |
| KC1 primary | 4 | 2 |
| KC1 sensitivity | 3 | 0 |
| KC2 primary | 3 | 0 |
| KC2 sensitivity | 3 | 0 |
| PC1 sensitivity | 2 | 0 |
| CM1 primary | 1 | 0 |
| CM1 sensitivity | 0 | 0 |
| PC1 primary | 0 | 0 |

Every Holm survivor comes from JM1 or KC1 — the two largest datasets (8708 and
1687 training modules in the primary track). This is a statement about
**statistical power, not about effect size**: the largest effects in the whole
grid occur on CM1 and PC1, the two smallest datasets, and none of them is
resolvable.

### The strongest effects are not the significant ones

| Rank | Dataset / Track / Model / Strategy | ΔAP | ΔAP-lift | 95% cluster CI | raw *p* | Holm *p* |
|---|---|---:|---:|---|---:|---:|
| Largest **positive** | CM1 / primary / svm / `random_oversample` | **+0.0638** | +0.678 | [−0.0702, +0.1751] | 0.338 | 1.000 |
| 2nd | CM1 / primary / svm / `class_weight` | +0.0611 | +0.650 | [−0.0740, +0.1790] | 0.380 | 1.000 |
| 3rd | PC1 / sensitivity / hist_gradient_boosting / `smote` | +0.0585 | +0.797 | [−0.0102, +0.1251] | 0.093 | 1.000 |
| Largest **negative** | PC1 / sensitivity / svm / `class_weight` | **−0.0858** | −1.169 | [−0.2071, +0.0240] | 0.115 | 1.000 |
| 2nd | CM1 / primary / random_forest / `smote` | −0.0741 | −0.788 | [−0.1861, +0.0145] | 0.133 | 1.000 |
| 3rd | PC1 / sensitivity / gradient_boosting / `random_oversample` | −0.0701 | −0.955 | [−0.1426, −0.0048] | 0.038 | 0.912 |

The largest positive effect in the grid, +0.0638 AP on CM1 with an SVM, has a
95% interval spanning **−0.070 to +0.175**. It is entirely consistent with a
substantial harm. CM1's primary track has 404 training modules and 38 positives;
that interval is what 38 positives buy.

This is the single most important row in the document to read correctly. A
report that quoted "+0.0638 AP, a 68% improvement in lift" without the interval
would be reporting noise as a finding.

*Figure:* `reports/figures/phase6_confidence_intervals.png`

---

## 6. Dataset-level findings

Mean ΔAP by dataset and track, averaged over the models where the strategy is
defined:

| Dataset | Track | Prevalence | `class_weight` | `random_oversample` | `smote` |
|---|---|---:|---:|---:|---:|
| CM1 | primary | 0.0941 | **+0.0181** | **+0.0114** | −0.0037 |
| CM1 | sensitivity | 0.1044 | −0.0056 | +0.0010 | **+0.0093** |
| JM1 | primary | 0.1935 | −0.0009 | −0.0047 | +0.0007 |
| JM1 | sensitivity | 0.2251 | −0.0023 | −0.0015 | **+0.0040** |
| KC1 | primary | 0.1547 | −0.0177 | −0.0127 | −0.0058 |
| KC1 | sensitivity | 0.2601 | −0.0118 | −0.0125 | −0.0051 |
| KC2 | primary | 0.2038 | −0.0118 | −0.0199 | −0.0237 |
| KC2 | sensitivity | 0.2800 | +0.0009 | +0.0010 | +0.0018 |
| PC1 | primary | 0.0699 | −0.0116 | −0.0086 | −0.0033 |
| PC1 | sensitivity | 0.0734 | −0.0335 | −0.0143 | −0.0115 |

**Prevalence does not predict benefit.** The two lowest-prevalence datasets
behave in opposite directions: CM1 (9.41%) shows the grid's only consistently
positive dataset-level means in the primary track, while PC1 (6.99%) is negative
under every strategy in both tracks, and most negative of all in its sensitivity
track. If balancing worked by correcting imbalance, PC1 — the most imbalanced
dataset in the study — should have benefited most. It benefited least.

KC1 is the most consistently harmed dataset and is also the one whose primary
track is most affected by duplication: **40.7% of its modules collapse into
feature-identical clusters**, the highest in the study. Both of its Holm
survivors are `random_forest`. A plausible reading is that on KC1 the balancing
strategies are amplifying an already heavily replicated minority signal, but this
is an observation about a correlation between two dataset properties, not a
demonstrated mechanism, and Phase 6 does not test it.

**AP must not be compared across datasets directly.** KC2 reaches AP ≈ 0.55
under `none` and PC1 ≈ 0.26, but KC2's prevalence is nearly three times PC1's.
In lift terms PC1's best configuration achieves 5.81× the no-skill baseline and
KC2's 3.25×. The ΔAP-lift column exists for exactly this reason, and all
cross-dataset statements in this document are made in lift or in sign, never in
raw AP.

*Figure:* `reports/figures/phase6_delta_ap_by_dataset.png`

---

## 7. Model-level findings

Mean ΔAP by model, pooled over datasets and both tracks:

| Model | `class_weight` | `random_oversample` | `smote` |
|---|---:|---:|---:|
| `majority` | n/a | 0.0000 | 0.0000 |
| `logistic_regression` | −0.0027 | −0.0079 | −0.0116 |
| `decision_tree` | −0.0064 | −0.0048 | −0.0002 |
| `random_forest` | **−0.0196** | **−0.0230** | −0.0130 |
| `gradient_boosting` | −0.0124 | −0.0132 | −0.0137 |
| `hist_gradient_boosting` | −0.0017 | +0.0031 | **+0.0177** |
| `xgboost` | −0.0040 | −0.0020 | +0.0044 |
| `svm` | −0.0065 | **+0.0066** | −0.0066 |
| `knn` | n/a | −0.0133 | −0.0105 |

`random_forest` is the clearest casualty: negative under all three strategies,
worst mean under two of them, and the source of **five of the six Holm
survivors**. A bagged ensemble of unpruned trees already weights the minority
class implicitly through bootstrap variance; adding duplicated or interpolated
minority points appears to degrade its ranking rather than sharpen it.

`hist_gradient_boosting` is the only model with a positive mean under two of the
three strategies, and the only one whose `smote` mean (+0.0177) is larger than
any strategy's overall mean by a factor of four. Section 11 treats it as the
Phase 7 candidate, with the caveats it requires.

### Dataset × model interaction

Sign consistency across the five datasets, primary track (cells improved / 5):

| Model | `class_weight` | `random_oversample` | `smote` |
|---|---|---|---|
| `decision_tree` | 1/5 | 2/5 | 3/5 |
| `gradient_boosting` | 3/5 | 2/5 | 1/5 |
| `hist_gradient_boosting` | 2/5 | 2/5 | 3/5 |
| `knn` | — | 1/5 | 2/5 |
| `logistic_regression` | 2/5 | 0/5 | 1/5 |
| `majority` | — | 0/5 | 0/5 |
| `random_forest` | 1/5 | 1/5 | 1/5 |
| `svm` | 2/5 | 3/5 | 2/5 |
| `xgboost` | 2/5 | 1/5 | 2/5 |

**No model × strategy combination improves on more than three of five datasets.**
Not one is consistent in sign across the grid. The interaction is not a
structured pattern that a practitioner could exploit as a rule — it is closer to
noise around a small negative mean, with `random_forest` as the one systematic
exception in the negative direction.

*Figure:* `reports/figures/phase6_delta_ap_by_model.png`

---

## 8. Duplicate-policy sensitivity

125 model × dataset × strategy cells exist in both tracks.

| | Value |
|---|---:|
| Cells with the same sign in both tracks | **82 / 125 (65.6%)** |
| Correlation of ΔAP across tracks | **0.367** |
| Holm survivors, primary track | 4 |
| Holm survivors, sensitivity track | 2 |
| Survivor combinations appearing in **both** tracks | **1** (JM1 / random_forest / `random_oversample`) |

| Strategy | mean ΔAP primary | mean ΔAP sensitivity | mean shift |
|---|---:|---:|---:|
| `class_weight` | −0.0048 | −0.0104 | −0.0056 |
| `random_oversample` | −0.0069 | −0.0053 | +0.0016 |
| `smote` | −0.0072 | −0.0003 | +0.0069 |

Two findings, of opposite character:

**The qualitative conclusion is robust.** Both tracks give negative means for all
three strategies (bar `smote`'s −0.0003, which is indistinguishable from zero),
both give zero Holm-significant benefits, and every Holm survivor in both tracks
favours `none`. The headline answer to RQ3 does not depend on the duplicate
policy.

**The cell-level effects are not robust.** A correlation of 0.367 and sign
agreement of only 65.6% mean that **roughly one configuration in three flips
direction when exact duplicates are removed**. Any claim of the form "balancing
strategy X helps model Y on dataset Z" is therefore unstable under a defensible
change in data policy, and none should be made from this grid. This reinforces
rather than contradicts the main conclusion: the per-cell effects that a naive
reading would seize on are precisely the ones that do not replicate.

The cluster structure explains why the two tracks differ at all. In the primary
track, feature-identical groups collapse 9.9% (CM1) to **40.7% (KC1)** of
modules; in the sensitivity track the collapse is 0.3% to 1.3%. The residual ~1%
after exact de-duplication is not a leak — it is the population of rows with
identical feature vectors but **conflicting labels**, which exact de-duplication
by construction cannot remove. Those rows are an irreducible noise floor on
every dataset in this study.

*Figure:* `reports/figures/phase6_primary_vs_sensitivity.png`

---

## 9. SMOTE feasibility audit

**450 fold-model records; 478,656 synthetic observations audited.** Nothing was
repaired, rounded, clipped, discarded or regenerated.

### What SMOTE cannot violate, and why that is not reassurance

Four of the six Group A integrity rules, and the whole of Group C (range) and
Group D (observed lower bounds), are **linear or convex constraints**. A convex
combination of two points that satisfy such a constraint satisfies it too.
SMOTE interpolates, so it is **mathematically incapable** of violating them.

The measured rates confirm this exactly:

| Check | Synthetic violations | Rate |
|---|---:|---:|
| `cyclomatic_lt_1` | 0 | 0.00% |
| `loc_not_positive` | 0 | 0.00% |
| `negative_value` | 0 | 0.00% |
| `uniq_op_exceeds_total` | 0 | 0.00% |
| `uniq_opnd_exceeds_total` | 0 | 0.00% |
| Outside the fold's observed range (Group C) | 0 | 0.00% |
| Below an observed minimum of 1 (Group D) | 0 | 0.00% |

**These zeros are a property of interpolation geometry, not evidence that the
synthetic modules are plausible.** Reporting them as a clean bill of health
would be the central error available in this section, and this document does not
make it. The audit's discriminating power lies entirely in the two checks below.

### Group A: the Halstead length identity

| Population | Rate of ≥1 Group A violation |
|---|---:|
| Synthetic observations | **3.66%** (17,541 / 478,656) |
| Real **minority** training rows (like-for-like) | **2.14%** |
| All real training rows (pooled) | 1.54% |

Every one of the 17,541 violations is `halstead_length_identity`
(*n* ≠ total_Op + total_Opnd). This is an **equality**, not an inequality, so
convexity does not protect it: interpolating a clean module with a violating one
produces an intermediate residual, which is still a violation. SMOTE therefore
**spreads** an existing data-quality defect from the rows that carry it to their
interpolants, raising the rate by roughly 1.7× over the minority baseline.

The like-for-like baseline matters here. The audit module's built-in `real_*`
fields pool the entire training fold, but every synthetic row is an interpolant
of two *minority* modules. A minority-only baseline was added so the comparison
is between comparable populations; it is the one quoted above and the one the
conclusions use.

By dataset (synthetic vs real minority):

| Dataset | Track | Synthetic | Real minority |
|---|---|---:|---:|
| CM1 | both | 0.00% | 0.00% |
| JM1 | primary | 3.91% | 2.08% |
| JM1 | sensitivity | 5.24% | 2.62% |
| KC1 | primary | 0.42% | 0.38% |
| KC1 | sensitivity | 0.00% | 0.00% |
| KC2 | primary | **11.46%** | 5.88% |
| KC2 | sensitivity | 8.34% | 4.76% |
| PC1 | primary | 1.70% | 1.61% |
| PC1 | sensitivity | 2.48% | 1.79% |

KC2 is the worst affected in both absolute rate and amplification. CM1 is free of
the defect entirely, in both real and synthetic rows.

### Group B: integrality — the dominant artefact

| Metric class | Synthetic fractional | Real minority fractional |
|---|---:|---:|
| **Strictly integer** (lOCode, lOComment, lOBlank, lOCodeAndComment) | **86.72%** (415,098) | **0.0000%** |
| **Nominally count-valued** (10 metrics) | **98.62%** (472,065) | **0.0000%** |

This is the finding. **Roughly seven in eight synthetic modules claim a
fractional number of lines of code, comments or blank lines, and 98.6% carry a
fractional value in at least one count-valued metric — against a real minority
baseline of exactly zero in both cases.**

(The 0.0370% fractional rate in the *pooled* real rows comes from majority-class
modules; no minority-class training row in any fold of any dataset is fractional
in these metrics.)

A module with 14.3 lines of code does not exist. SMOTE is not generating rare
real modules here; it is generating points in a continuous relaxation of a
discrete space.

### Variation across dataset, model and fold

- **By fold**, within a dataset and track, the Group A rate varies modestly:
  standard deviations of 0.0000 (CM1, KC1 sensitivity) to 0.0399 (KC2 primary),
  with KC2 primary ranging 5.08%–17.17% across its five folds.
- **By model**, variation collapses to **two regimes, not nine**. SMOTE runs
  inside the pipeline, so it sees RobustScaler-transformed features for the
  models that need scaling and raw features for the rest. Scaling changes which
  neighbours are nearest and therefore which pairs get interpolated. Verified:
  within a (dataset, track, fold, scaling-regime) group, **all models produce an
  identical synthetic set** (max 1 distinct value across all 100 groups). The
  two regimes differ little in outcome — mean Group A rate 3.53% unscaled vs
  3.01% scaled.
- Synthetic rows produced in scaler space are mapped back with
  `inverse_transform` before auditing, because a claim about branch counts is
  meaningless in RobustScaler units.

### Interpretation

Per Decision 10, this infeasibility is **a limitation on what the SMOTE result
can be claimed to mean, not grounds for setting the SMOTE result aside**.

The measured performance stands: `smote` has a mean ΔAP of −0.0037 and zero
Holm-significant effects in either direction. What the audit constrains is the
*generalisation*. A statement that "SMOTE augments the minority class with
plausible additional defective modules" is **not supported** — 86.7% of those
modules are arithmetically impossible as software artefacts. A statement that
"SMOTE's continuous relaxation of the minority region did not improve ranking
quality on these datasets" **is** supported, and is the claim this study makes.

*Table:* `reports/tables/phase6_smote_feasibility.csv` (450 rows)

---

## 10. Answer to RQ3

> **Does correcting class imbalance improve defect prediction?**

**On these five datasets, with these nine models, measured by threshold-free
ranking quality: no.**

The evidence, in order of strength:

1. **Zero of 250 pre-declared contrasts show a Holm-significant benefit.** Six
   show Holm-significant harm. The asymmetry is not marginal.
2. **All three strategies have negative central tendency** on both ΔAP and
   ΔAP-lift, in both duplicate-policy tracks.
3. **A minority of cells improve** — 31% to 39%, depending on strategy — which is
   what an ineffective intervention with symmetric noise would produce.
4. **No model × strategy combination is consistent in sign** across more than
   three of five datasets.
5. **The per-cell effects do not replicate** across a defensible change in
   duplicate policy: sign agreement 65.6%, correlation 0.367.

### Why this is not a null result about balancing in general

Two boundaries must be stated, because they are what makes the conclusion
usable rather than overreaching.

**This is a statement about ranking, not about operating points.** AP measures
how well a model orders modules by risk. Balancing primarily shifts a model's
*calibration* and therefore its default decision boundary. Phase 5 already
established that the threshold can be chosen explicitly from inner-fold data
under five policies — and once it is, the work that balancing would have done
implicitly has already been done explicitly, and better, because it is tuned to
a stated objective. **The right comparison is not "balancing versus nothing" but
"balancing versus choosing a threshold on purpose", and this study does the
latter.** That framing explains the result rather than explaining it away, and
it is testable: it predicts that balancing would look more useful in a study that
left every threshold at 0.5. That is a study design flaw, not a benefit of
balancing.

**Power is a genuine limit on the negative claim.** Only JM1 and KC1 produced any
Holm survivors. On CM1 (404 modules, 38 positives) the grid's largest effects
carry intervals ±0.12 wide. For CM1 and PC1 the honest statement is **"no effect
was detectable"**, which is weaker than **"no effect exists"**. The pooled
direction across all five datasets and the total absence of positive survivors
are what carry the conclusion, not any single dataset.

### The trap this analysis was designed to avoid

Selecting the configuration with the highest raw AP in each dataset × policy cell
would choose a **balanced** configuration in **7 of 10** cells, and in **47 of
90** dataset × policy × model cells. A report built that way would conclude that
balancing helps, and would be wrong: not one of those advantages survives paired
resampling and Holm correction. The gap between "highest number" and "defensible
difference" is the entire content of this phase.

---

## 11. Implications for Phase 7

**Carry `none` forward as the default.** It is the reference, it is never
significantly beaten, it beats two strategies significantly on the two datasets
with the power to tell, and it is the simplest and cheapest option. Nothing in
250 contrasts justifies displacing it.

Phase 7 (hyperparameter tuning) should therefore tune **unbalanced** pipelines,
with two qualifications.

**One combination warrants investigation, at low priority:
`hist_gradient_boosting` + `smote`.**

| Dataset | Track | ΔAP | 95% cluster CI | raw *p* | Holm *p* |
|---|---|---:|---|---:|---:|
| CM1 | primary | −0.0225 | [−0.1123, +0.0863] | 0.861 | 1.000 |
| CM1 | sensitivity | +0.0520 | [−0.0112, +0.1328] | 0.105 | 1.000 |
| JM1 | primary | +0.0063 | [−0.0072, +0.0195] | 0.365 | 1.000 |
| JM1 | sensitivity | +0.0124 | [+0.0003, +0.0236] | 0.046 | 1.000 |
| KC1 | primary | +0.0392 | [+0.0055, +0.0734] | 0.021 | 0.483 |
| KC1 | sensitivity | +0.0020 | [−0.0271, +0.0328] | 0.858 | 1.000 |
| KC2 | primary | −0.0261 | [−0.0793, +0.0245] | 0.317 | 1.000 |
| KC2 | sensitivity | −0.0016 | [−0.0452, +0.0439] | 0.992 | 1.000 |
| PC1 | primary | +0.0567 | [−0.0166, +0.1139] | 0.130 | 1.000 |
| PC1 | sensitivity | +0.0585 | [−0.0102, +0.1251] | 0.093 | 1.000 |

Positive in 7 of 10 cells, two with raw *p* < 0.05, largest mean ΔAP in the grid
(+0.0107 primary track). **It is also the best of 25 model × strategy
combinations examined after the fact, which is exactly the condition under which
a spurious maximum appears** — and it survives Holm nowhere. It should be treated
as a hypothesis to be tested on held-out data in a later phase, **not** as a
finding, and not as licence to tune a SMOTE pipeline as a favourite.

**`random_forest` should not be paired with any balancing strategy.** Negative
under all three, source of five of six Holm survivors. This is the one
actionable negative recommendation Phase 6 produces.

**Phase 7 must not read this phase's cell-level numbers as a starting grid.** A
third of them change sign under a change in duplicate policy. The transferable
results are the three conclusions above, not the 340-cell table.

---

## 12. Limitations

1. **Threshold-free metric only.** Every conclusion concerns AP, hence ranking.
   Phase 6 does not test whether balancing improves a *thresholded* operating
   point under a fixed 0.5 cutoff — a setting where it would very likely help,
   and where Phase 5 showed explicit threshold selection helps more.
2. **Power.** Only JM1 and KC1 can resolve effects of this size. CM1 and PC1
   support "not detectable", not "not present". The Holm correction with m = 25
   is strict by design and was frozen before the results were seen.
3. **Bootstrap resolution.** 2000 resamples floor the two-sided *p*-value at
   0.001. Six contrasts sit on that floor and are reported as *p* < 0.001.
4. **Five datasets are not a population.** All are NASA/PROMISE, all are static
   product metrics on C/C++ and Java modules, all share the same 21-feature
   schema and the same known quality defects. Generalisation beyond this family
   is not supported.
5. **Default hyperparameters.** All models ran at library defaults. A tuned model
   may respond to balancing differently; Phase 7 will partially address this,
   but only for the unbalanced pipelines it carries forward.
6. **One sampler configuration per strategy.** SMOTE ran at k = 5 (capped by
   minority count), `random_oversample` to full parity. Variants — BorderlineSMOTE,
   ADASYN, partial resampling ratios — were not tested and are outside Decision 10.
7. **SMOTE audit covers the outer-fold sampler.** The inner folds used for
   threshold selection also invoke SMOTE; those samplers were not separately
   audited. The outer fold is the one that produced the out-of-fold predictions
   all statistics rest on.
8. **The audit's zeros are structural.** As Section 9 states, only integrality
   and the Halstead identity carry information; the other checks cannot fire
   against an interpolating sampler and must not be read as validation.
9. **`class_weight` is three mechanisms, not one.** Results are pooled under one
   label across `class_weight="balanced"`, `scale_pos_weight` and balanced
   `sample_weight`. They are not guaranteed to behave identically.
10. **No test-set evidence.** Phase 11 has not occurred. Nothing here is a
    generalisation estimate; all figures are cross-validated on training data
    under a sealed-test protocol.

---

## 13. Exact numerical tables

| File | Rows | Contents |
|---|---:|---|
| `reports/tables/phase6_strategy_effects.csv` | 360 | AP, AP-lift, ΔAP, ΔAP-lift, relative ΔAP, prevalence and status for every cell of the design, including the 20 `not_applicable` |
| `reports/tables/phase6_statistical_comparisons.csv` | 250 | Every primary contrast: paired ΔAP and ΔAP-lift, cluster and module 95% intervals, raw and Holm-adjusted *p* (both schemes), family label, cluster and module counts, direction, significance flags |
| `reports/tables/phase6_model_summary.csv` | 25 | Per model × strategy: mean, median, min, max ΔAP, mean ΔAP-lift, cells improved (9 models × 3 strategies, less the 2 undefined `class_weight` rows) |
| `reports/tables/phase6_dataset_summary.csv` | 30 | Per dataset × track × strategy: mean and median ΔAP, mean ΔAP-lift, prevalence, cells improved |
| `reports/tables/phase6_sensitivity_summary.csv` | 125 | Per cell present in both tracks: ΔAP in each, the between-track shift, sign agreement |
| `reports/tables/phase6_smote_feasibility.csv` | 450 | Per dataset × track × model × fold: synthetic and real counts, every Group A rule, integrality by metric class, range and lower-bound checks, minority-only baselines, k, scaling regime |

Figures (all in `reports/figures/`):

| File | Shows |
|---|---|
| `phase6_delta_ap_by_strategy.png` | Distribution of ΔAP per strategy, both tracks, shared scale |
| `phase6_delta_ap_by_model.png` | Mean ΔAP by model and strategy, primary track |
| `phase6_delta_ap_by_dataset.png` | Mean ΔAP by dataset and strategy, both tracks |
| `phase6_confidence_intervals.png` | Forest plot of all 125 primary-track contrasts with cluster intervals; Holm survivors highlighted |
| `phase6_primary_vs_sensitivity.png` | ΔAP in one track against the other, 125 paired cells |

---

## 14. Reproducibility

| Item | Value |
|---|---|
| Seed | 42 (splits, folds, estimators, samplers, bootstrap) |
| Outer CV | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| Inner CV | `StratifiedKFold(n_splits=5, shuffle=True, random_state=43)` |
| Bootstrap | 2000 resamples, 95% percentile, seed 42 |
| Source of every statistic | Persisted out-of-fold predictions in `experiments/oof/` (340 files) |
| Models trained during this analysis | **0** |
| Test-set evaluations | **0** |
| Raw data modified | **None** — `data/raw/` is checksum-verified and untouched |

Commands:

```bash
# 1. Pre-analysis integrity audit (15 checks; refuses to continue on failure)
python scratchpad/phase6_audit.py

# 2. Effects, 250 paired contrasts, Holm correction, 5 figures, 5 tables
#    (~35 min; checkpointed and resumable)
python scripts/06_statistical_analysis.py

#    Redraw figures from the saved tables without re-bootstrapping:
python scripts/06_statistical_analysis.py --figures-only

# 3. SMOTE feasibility audit (replays the sampler; trains nothing)
python scripts/06_smote_feasibility_audit.py

# 4. Tests
python -m pytest tests/ -q     # 277 tests
```

Determinism notes:

- The contrast script checkpoints to
  `phase6_statistical_comparisons.partial.csv` after each batch of 12 and
  resumes from it, so an interrupted run does not restart.
- `random_forest` OOF scores are reproducible to one float64 ULP but **not
  byte-identical** across runs, because its multithreaded fit does not fix
  floating-point reduction order. Any integrity check on these artefacts must
  test numerical equivalence, not file hashes. See Section 3.
- The SMOTE replay is asserted deterministic by
  `tests/test_phase6_analysis.py::test_replay_is_deterministic_so_it_reproduces_the_grids_sampler`.
  This is what licenses auditing synthetic rows the grid did not persist.
