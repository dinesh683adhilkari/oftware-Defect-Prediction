# Phase 7 — Hyperparameter Tuning: Results and Inference

**Research question addressed:** RQ4 (configuration component) — *does hyperparameter
tuning improve discrimination beyond the library-default configurations used in
Phases 4–6?*

**Status:** complete. 70/70 cells ran, 19,850 fits, 18.00 h wall time, zero
failures. Every number below comes from the Phase 7 artefacts listed in §11; no
model was refitted to write this report.

**The test set was never unsealed.** No model has been selected — selection is
Phase 11, and the protocol permits exactly one test evaluation, for the selected
model. Every result row carries `test_evaluated=False` and `NaN` `test_*`
columns.

---

## 1. Purpose

Phases 4–6 compared nine models, five threshold policies and four balancing
strategies — all at **library defaults**. Every conclusion up to that point was
therefore a statement about default configurations, and a reader is entitled to
ask whether the models were simply under-configured, and whether Phase 6's
finding that balancing does not help would survive tuning.

Phase 7 (Decision 11) answers the first question directly and bounds the second.

The question is narrow by design: **for a given dataset, duplicate policy and
model, does a nested hyperparameter search change ranking quality by an amount
that survives paired resampling and correction for the number of comparisons
made?**

---

## 2. Frozen design (Decision 11)

| Element | Frozen value |
|---|---|
| Candidates | 6 confirmatory (`balancing=none`) + 1 exploratory (`hist_gradient_boosting` + SMOTE) |
| Confirmatory models | `random_forest`, `hist_gradient_boosting`, `logistic_regression`, `gradient_boosting`, `xgboost`, `svm` |
| Datasets × policies | 5 × 2 |
| Cells | 70 |
| Fits | 19,850 |
| Search spaces | Frozen, fingerprint `00f3574d994d40ea` |
| Search objective | Average precision (threshold-free) |
| Selection rule | Highest mean inner-fold AP; ties to the earliest candidate |
| Primary estimand | ΔAP = AP(tuned) − AP(default), **pooled OOF AP**, paired on identical observations |
| Secondary estimand | ΔAP-lift = ΔAP ÷ prevalence |
| Bootstrap | Paired, **2,000 resamples**, **95% percentile**, **seed 42** |
| Primary interval | **Cluster bootstrap** over feature-identical groups |
| Secondary interval | **Module-level** bootstrap |
| Holm family | **dataset × duplicate_policy** — 10 families |
| m | **6**, confirmatory only |
| Exploratory arm | Reported beside the six, **excluded from the Holm correction** |
| Practical-significance cutoff | None |
| Seed | 42 |

### The nested structure

For each of the five outer folds of each cell:

1. Partition the outer *training* rows into five inner folds (`random_state=43`).
2. Fit every pre-declared candidate on each inner training split; score the
   held-out inner split.
3. Select the configuration with the highest mean inner-fold AP.
4. Select the five frozen thresholds from the **winner's** inner out-of-fold
   scores.
5. Refit the winner on the whole outer training fold and score the outer
   validation fold **once**.

The outer validation fold is touched exactly once, at step 5. It contributes
nothing to the configuration and nothing to the threshold.

**What the tuned AP therefore estimates.** Because the configuration is chosen
inside the fold and scored outside it, the tuned AP estimates the performance of
the **tuning procedure** — what a practitioner running this search on their own
data would obtain — not the performance of any single configuration. A
configuration chosen on all the data and then scored on the same data would be a
different, optimistically biased number.

**Per-fold selections are never collapsed.** Each outer fold keeps its own
choice. Their disagreement is measured and reported (§7) rather than averaged
away.

---

## 3. Contrast structure

**70 paired contrasts**, one per cell:

| Role | Contrasts | Holm-corrected? |
|---|---:|---|
| Confirmatory (6 models × 5 datasets × 2 policies) | **60** | Yes, m = 6 within each of 10 families |
| Exploratory (`hist_gradient_boosting` + SMOTE) | **10** | **No** — `p_cluster_holm` is `NaN` by design |

Each of the 10 dataset × duplicate_policy families holds 7 contrasts: 6
confirmatory plus 1 exploratory, with the exploratory one excluded from the
correction. Including it would have inflated every confirmatory *p*-value by 7/6
on the strength of a comparison declared non-confirmatory before the grid ran.

---

## 4. Inferential results

**These are the only results in this report that support a claim of effect.**

| | Count |
|---|---:|
| Confirmatory contrasts | **60** |
| Raw *p* < 0.05 (cluster) | **8** |
| **Holm-adjusted *p* < 0.05** | **4** |
| — favouring tuned | **4** |
| — favouring default | **0** |
| Cluster interval excludes zero | 8 |
| Module interval excludes zero | 9 |

### The four contrasts that survive Holm

| Dataset | Track | Model | ΔAP | 95% cluster CI | Holm *p* | Direction |
|---|---|---|---:|---|---:|---|
| JM1 | sensitivity | `xgboost` | **+0.0446** | [+0.0294, +0.0593] | < 0.001 | favours tuned |
| JM1 | sensitivity | `random_forest` | **+0.0273** | [+0.0171, +0.0381] | < 0.001 | favours tuned |
| JM1 | primary | `xgboost` | **+0.0258** | [+0.0108, +0.0392] | 0.006 | favours tuned |
| JM1 | sensitivity | `hist_gradient_boosting` | **+0.0138** | [+0.0040, +0.0229] | 0.036 | favours tuned |

**All four are on JM1**, the largest dataset in the study (8,708 / 7,129 training
modules). This is a statement about **statistical power, not effect size**: the
largest observed effect in the whole grid (+0.0511, KC2 primary `xgboost`) is not
among them, because KC2 has 417 training modules and its interval spans
[−0.0091, +0.1202].

### Raw-significant but not Holm-significant

Four further contrasts cleared *p* < 0.05 before correction and did not survive
it. They are listed so the correction's effect is visible, **not** as findings:

| Dataset | Track | Model | ΔAP | raw *p* | Holm *p* |
|---|---|---|---:|---:|---:|
| KC2 | sensitivity | `random_forest` | +0.0473 | 0.012 | 0.072 |
| KC2 | primary | `random_forest` | +0.0402 | 0.011 | 0.066 |
| CM1 | sensitivity | `random_forest` | +0.0217 | 0.037 | 0.222 |
| JM1 | primary | `logistic_regression` | −0.0021 | 0.017 | 0.085 |

The last row is worth noting: a statistically detectable but numerically
negligible **loss** of 0.002 AP on the largest dataset. Significance and
magnitude are independent, and JM1's sample size resolves effects too small to
matter.

*Figure:* `reports/figures/phase7_delta_ap_intervals.png`

---

## 5. Descriptive model-level effects

**The table below is descriptive. None of these averages is an inferential
result**, and no model may be ranked or selected from them. Each is a mean over
10 cells (5 datasets × 2 policies), reported because the direction and spread
are informative, not because they are tested.

| Candidate | Role | mean ΔAP | median | min | max | cells improved | Holm survivors |
|---|---|---:|---:|---:|---:|---:|---:|
| `xgboost` | confirmatory | **+0.0227** | +0.0261 | −0.0143 | +0.0511 | 8/10 | 2 |
| `random_forest` | confirmatory | **+0.0111** | +0.0167 | −0.0409 | +0.0473 | 7/10 | 1 |
| `logistic_regression` | confirmatory | +0.0022 | −0.0002 | −0.0162 | +0.0334 | 4/10 | 0 |
| `gradient_boosting` | confirmatory | −0.0035 | +0.0012 | −0.0362 | +0.0270 | 5/10 | 0 |
| `hist_gradient_boosting` | confirmatory | −0.0062 | +0.0004 | −0.0770 | +0.0266 | 5/10 | 1 |
| `svm` | confirmatory | **−0.0147** | −0.0186 | −0.0454 | +0.0111 | 3/10 | 0 |
| `hist_gradient_boosting` + SMOTE | **exploratory** | **−0.0157** | −0.0132 | −0.0562 | +0.0217 | **1/10** | n/a |

Mean tuned AP and mean default AP are recorded per candidate in
`phase7_model_summary.csv`; the largest gap is `xgboost` (0.4084 tuned vs 0.3857
default) and the largest reversal is the SVM (0.3498 vs 0.3645).

`hist_gradient_boosting` illustrates why the descriptive/inferential distinction
matters: its mean ΔAP is **negative** (−0.0062) yet it contributes one Holm
survivor (JM1 sensitivity, +0.0138). A mean over ten heterogeneous cells and a
test on one of them answer different questions.

### The exploratory arm

`hist_gradient_boosting` + SMOTE was carried into Phase 7 because Phase 6 found
it the only positive model × strategy signal (mean ΔAP +0.0107, 7/10 cells
positive) — while noting it survived Holm nowhere and was the post-hoc best of 25
combinations.

**It did not survive tuning.** Mean ΔAP −0.0157, improved in **1 of 10** cells,
the worst mean of any candidate in the phase. Two of its ten contrasts reach raw
*p* < 0.05 (JM1 primary −0.0134, *p* = 0.003; PC1 sensitivity −0.0562,
*p* = 0.046), both **against** it. It carries no Holm-adjusted *p*-value by
design and no confirmatory claim is made from it.

This is the outcome the exploratory designation existed to allow: a descriptive
signal was carried forward to be tested, and it failed.

*Figures:* `phase7_model_effects.png`, `phase7_tuned_vs_untuned.png`

---

## 6. Dataset-level effects

Mean ΔAP over the six confirmatory candidates:

| Dataset | Track | Prevalence | mean ΔAP | median | cells improved |
|---|---|---:|---:|---:|---:|
| JM1 | sensitivity | 0.2251 | **+0.0155** | +0.0092 | 5/6 |
| KC2 | primary | 0.2038 | +0.0146 | +0.0155 | 4/6 |
| KC2 | sensitivity | 0.2800 | +0.0116 | +0.0112 | 3/6 |
| JM1 | primary | 0.1935 | +0.0072 | +0.0049 | 3/6 |
| KC1 | primary | 0.1547 | −0.0002 | −0.0007 | 2/6 |
| PC1 | sensitivity | 0.0734 | −0.0017 | +0.0063 | 4/6 |
| PC1 | primary | 0.0699 | −0.0024 | −0.0029 | 3/6 |
| KC1 | sensitivity | 0.2601 | −0.0021 | −0.0067 | 3/6 |
| CM1 | sensitivity | 0.1044 | −0.0040 | +0.0022 | 3/6 |
| CM1 | primary | 0.0941 | **−0.0193** | −0.0198 | 2/6 |

JM1 and KC2 are the only consistently positive cells; CM1 primary is the most
negative. **AP must not be compared across datasets directly** — prevalence
ranges from 6.99% to 28.00% — so cross-dataset statements here are made in sign
and in lift, never in raw AP.

*Figure:* `phase7_delta_ap_by_dataset` is not part of this phase; see
`phase7_dataset_summary.csv` for the full table including the exploratory arm.

---

## 7. Hyperparameter stability

Decision 11 keeps the five per-fold selections separate. Their agreement is the
measured stability of the tuning procedure.

| Candidate | Fold agreement | Distinct configs / 5 folds |
|---|---:|---:|
| `logistic_regression` | 0.62 | 2.8 |
| `gradient_boosting` | 0.56 | 3.0 |
| `hist_gradient_boosting` | 0.56 | 3.0 |
| `xgboost` | 0.54 | 2.8 |
| `hist_gradient_boosting` + SMOTE | 0.46 | 3.5 |
| `random_forest` | 0.44 | 3.6 |
| `svm` | 0.44 | 3.6 |

Across all 70 cells, agreement ranges from **0.20 to 1.00** and distinct
configurations from **1.0 to 5.0**. **Exactly one cell** had all five folds agree
on a single configuration; **eight cells** had all five folds disagree.

This is the central caveat of the phase. A procedure that selects a different
configuration in nearly every fold is telling you the inner folds cannot resolve
the search space at these sample sizes. It does not invalidate the outer AP
estimate — that estimate is of the *procedure*, and the procedure genuinely is
this unstable — but it means **no single configuration is validated by Phase 7**,
and none should be quoted as "the tuned settings" for any model.

The most frequently selected configurations (each in 9–16 of 50 folds) are
recorded in `experiments/results/phase7_fold_details.csv`.

*Figure:* `phase7_hyperparameter_stability.png`

---

## 8. Inner-versus-outer optimism

The gap between a fold's winning inner AP and the AP that configuration then
achieved on the untouched outer fold is the winner's curse, measured directly:

| Candidate | mean inner AP | mean outer AP | optimism |
|---|---:|---:|---:|
| `svm` | 0.430 | 0.390 | **+0.039** |
| `xgboost` | 0.460 | 0.439 | +0.021 |
| `gradient_boosting` | 0.455 | 0.436 | +0.019 |
| `hist_gradient_boosting` | 0.458 | 0.439 | +0.019 |
| `random_forest` | 0.474 | 0.459 | +0.015 |
| `hist_gradient_boosting` + SMOTE | 0.462 | 0.447 | +0.014 |
| `logistic_regression` | 0.462 | 0.449 | +0.013 |

Across all 70 cells the optimism ranges from **−0.0292 to +0.1401**, mean
**+0.0200**, and is **positive in 52 of 70 cells**.

The inner score is what the search saw; the outer score is what the choice was
actually worth. A study that reported the inner number would have overstated
tuning's benefit by roughly 0.02 AP on average — comparable to the entire effect
being measured. This is precisely what the nesting exists to prevent, and the
magnitude is reported rather than assumed.

---

## 9. Duplicate-policy sensitivity

35 candidate × dataset cells exist in both tracks.

| | Value |
|---|---:|
| Same sign in both tracks | **20 / 35 (57%)** |
| Correlation of ΔAP across tracks | **0.335** |
| Holm survivors, primary track | 1 |
| Holm survivors, sensitivity track | 3 |

**The qualitative conclusion is robust**: both tracks give the same overall
picture, and every Holm survivor in both tracks favours tuning.

**The cell-level effects are not.** With 57% sign agreement, roughly **two in
five** configurations reverse direction when exact duplicates are removed. No
claim of the form "tuning helps model X on dataset Y" is supportable from this
grid, and none is made.

*Figure:* `phase7_primary_vs_sensitivity.png`

---

## 10. Interpretation and limitations

### What Phase 7 establishes

1. **Tuning helps, but rarely detectably.** 4 of 60 confirmatory contrasts
   survive correction; all favour tuning; none favours the default.
2. **Gradient-boosted trees are the most responsive family** descriptively
   (`xgboost` +0.0227, 8/10 cells; `random_forest` +0.0111, 7/10).
3. **The SVM was not improved** (−0.0147, 3/10 cells) and carries the largest
   optimism (+0.039), consistent with its search space being the least suited to
   these features.
4. **Phase 6's exploratory SMOTE signal did not replicate under tuning**
   (−0.0157, 1/10 cells).

### Limitations

1. **Power.** Only JM1 produced Holm survivors. For CM1, KC1, KC2 and PC1 the
   honest statement is *"no effect was detectable"*, which is weaker than *"no
   effect exists"*. The largest point estimate in the grid (KC2 primary
   `xgboost`, +0.0511) is not significant.
2. **Holm with m = 6 is strict** and was frozen before results were seen.
3. **Bootstrap resolution.** 2,000 resamples floor the two-sided *p*-value; the
   three contrasts shown as < 0.001 sit on that floor and are never reported as
   *p* = 0.
4. **No configuration is validated.** Per-fold selection is unstable (§7); Phase
   7 validates a *procedure*, not a settings list.
5. **Cell-level results do not replicate** across duplicate policies (57% sign
   agreement).
6. **Threshold selection carries the winner's curse.** Thresholds come from the
   winning configuration's inner scores, which are optimistic. This affects
   threshold-dependent metrics only; AP is threshold-free and is unaffected.
7. **Search spaces are bounded.** A larger space might find more, but would also
   enlarge the winner's curse; the spaces were frozen at `00f3574d994d40ea`
   before the grid ran.
8. **Five NASA/PROMISE datasets are not a population.** Generalisation beyond
   this family is not supported.
9. **No test-set evidence.** Phase 11 has not occurred.

### What Phase 7 does *not* establish

It does not rank models, does not select one, and does not licence quoting any
model's tuned AP as its performance. Model selection is Phase 11.

---

## 11. Artefacts

| File | Contents |
|---|---|
| `experiments/results/phase7_results.csv` | 350 rows (70 cells × 5 threshold policies) |
| `experiments/results/phase7_fold_details.csv` | 350 rows: per-fold configuration, inner/outer AP, thresholds |
| `experiments/results/phase7_candidate_scoreboard.csv` | 3,900 rows: every candidate's inner AP in every fold |
| `experiments/results/phase7_manifest.json` | Per-cell timings, seed, search-space fingerprint |
| `experiments/oof_tuned/*.csv` | 70 tuned out-of-fold prediction files |
| `reports/tables/phase7_statistical_comparisons.csv` | 70 contrasts with intervals and Holm-adjusted *p* |
| `reports/tables/phase7_tuning_results.csv` | Per-cell AP tuned vs default |
| `reports/tables/phase7_selected_hyperparameters.csv` | Fold agreement, modal configuration, optimism |
| `reports/tables/phase7_model_summary.csv` | Per candidate |
| `reports/tables/phase7_dataset_summary.csv` | Per dataset × policy |
| `reports/tables/phase7_sensitivity_summary.csv` | Primary vs sensitivity, 35 paired cells |
| `reports/figures/phase7_*.png` | 5 figures |

## 12. Reproducibility

| Item | Value |
|---|---|
| Seed | 42 (splits, folds, estimators, search, bootstrap) |
| Outer CV | `StratifiedKFold(5, shuffle=True, random_state=42)` |
| Inner CV | `StratifiedKFold(5, shuffle=True, random_state=43)` |
| Search-space fingerprint | `00f3574d994d40ea` |
| Bootstrap | 2,000 resamples, 95% percentile, seed 42 |
| Cells / fits / runtime | 70 / 19,850 / 18.00 h |
| Models trained during analysis | 0 |
| Test-set evaluations | **0** |
| `data/raw/` | Unmodified |

```bash
python scripts/07_run_tuning_experiments.py --dry-run   # plan and budget
python scripts/07_run_tuning_experiments.py             # the grid (18 h)
python scripts/07_statistical_analysis.py               # contrasts, tables, figures
python scripts/07_statistical_analysis.py --figures-only
```

`random_forest` and `xgboost` out-of-fold scores reproduce to roughly 1e-16 and
3e-8 respectively rather than byte-identically, because their multithreaded fits
do not fix floating-point reduction order. Average precision is unaffected at
reporting precision. Any integrity check on these artefacts must test numerical
equivalence, not file hashes.
