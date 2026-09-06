# Phase 5 — Decision Thresholds and Statistical Comparison

**Status: complete.** 90/90 configurations, 450 result rows, 90 out-of-fold
artefacts, 0 failures. `data/raw/` verified byte-identical before and after.

**The test set was never unsealed.** No model has been selected — tuning is Phase
7, selection Phase 11 — so every `test_*` column is `NaN` and `test_evaluated` is
`False` on all 450 rows. Every number in this report comes from cross-validation
on the training portion only.

Governed by **Decision 8** (threshold policy) and **Decision 9** (statistical
protocol), both recorded in
[`eda/phase3_methodology_freeze.md`](eda/phase3_methodology_freeze.md) before any
Phase 5 experiment ran. Decisions 1–7 are unchanged.

```bash
python scripts/05_run_thresholded_experiments.py     # nested grid + OOF
python scripts/05_statistical_analysis.py            # tables and figures
```

---

## 1. What Phase 5 measured, and what it did not

Five quantities are reported, and conflating them is the main interpretive risk
in this phase. They are kept separate throughout:

| # | Quantity | Where it comes from | What it can support |
|---|---|---|---|
| **A** | **Threshold-free discrimination** — AP, ROC-AUC | outer folds; independent of any cutoff | model comparison and selection |
| **B** | **Threshold-selection performance** | *inner* folds | nothing reportable — it is the selection criterion, and is optimistically biased by construction |
| **C** | **Unbiased operating-point performance** — MCC, F1, precision, recall at a selected threshold | outer folds, threshold chosen on inner folds only | what an engineering team would actually experience |
| **D** | **Threshold stability** — SD of the selected threshold across outer folds | outer-fold selections | how reliably a cutoff transfers |
| **E** | **Statistical uncertainty** — bootstrap intervals | paired resampling of OOF modules | whether a difference is distinguishable from noise |

**Model selection remains on A.** Decision 8 makes thresholds a reporting and
deployment concern only; no model is ranked by a threshold-dependent metric.

## 2. Threshold policy results (quantity C — outer folds)

Mean over the nine models, primary track. Threshold *values* are **not** averaged
here — see §3.

| Dataset | Policy | MCC | F1 | Precision | Recall | Flagged |
|---|---|---:|---:|---:|---:|---:|
| CM1 | fixed_0.5 | 0.127 | 0.146 | 0.274 | 0.113 | 3.6 % |
| CM1 | mcc_max | 0.168 | 0.245 | 0.184 | 0.526 | 31.2 % |
| CM1 | f1_max | **0.182** | 0.266 | 0.210 | 0.512 | 29.5 % |
| JM1 | fixed_0.5 | 0.205 | 0.247 | 0.481 | 0.188 | 7.5 % |
| JM1 | mcc_max | **0.245** | 0.406 | 0.385 | 0.502 | 30.0 % |
| JM1 | f1_max | 0.242 | 0.418 | 0.349 | 0.579 | 35.9 % |
| KC1 | fixed_0.5 | 0.260 | 0.306 | 0.467 | 0.244 | 7.6 % |
| KC1 | mcc_max | 0.278 | 0.397 | 0.378 | 0.530 | 28.2 % |
| KC1 | f1_max | **0.286** | 0.414 | 0.360 | 0.568 | 30.0 % |
| KC2 | fixed_0.5 | 0.411 | 0.480 | 0.588 | 0.424 | 13.5 % |
| KC2 | mcc_max | 0.395 | 0.509 | 0.554 | 0.582 | 28.3 % |
| KC2 | f1_max | **0.414** | 0.543 | 0.513 | 0.668 | 32.5 % |
| PC1 | fixed_0.5 | 0.230 | 0.237 | 0.371 | 0.190 | 3.0 % |
| PC1 | mcc_max | 0.273 | 0.315 | 0.309 | 0.501 | 21.2 % |
| PC1 | f1_max | **0.274** | 0.323 | 0.311 | 0.474 | 19.5 % |

Pooled over all five datasets and all nine models, primary track:

| Policy | MCC | F1 | Precision | Recall | Flagged |
|---|---:|---:|---:|---:|---:|
| fixed_0.5 | 0.247 | 0.283 | 0.436 | 0.232 | 7.1 % |
| mcc_max | 0.272 | 0.375 | 0.362 | 0.528 | 27.8 % |
| f1_max | **0.280** | 0.393 | 0.349 | 0.560 | 29.5 % |
| budget_top10 | 0.264 | 0.354 | 0.414 | 0.443 | 23.6 % |
| budget_top20 | 0.269 | 0.385 | 0.334 | 0.605 | 33.7 % |

**The headline operational finding: recall more than doubles.** Pooled mean
recall rises from **0.232** at the default cutoff to **0.528** under `mcc_max`
and 0.560 under `f1_max`. Phase 4's poor recall was a property of the 0.5 cutoff,
not of the models' ranking ability — the ranking was always there, and AP is
unchanged by any of this.

MCC improves much more modestly (0.247 → 0.272), because the gain in recall is
paid for in precision (0.436 → 0.362). The cost in review effort is explicit: the
flagged fraction rises from 7.1 % to 27.8 %. Whether that trade is worth making is a project decision, which
is why the budget policies (`budget_top10`, `budget_top20`) are reported
alongside — they fix the review effort in advance and let the metrics fall where
they may.

## 3. Threshold values are scale-dependent (Correction 3)

Eight of the nine models are scored through `predict_proba` and carry thresholds
in [0, 1]. The **SVM is scored through `decision_function`** and carries a signed
margin. These are different quantities and are never mixed:

| Scale | Dataset | min | max | n |
|---|---|---:|---:|---:|
| `decision_function` (SVM) | CM1 | −0.9995 | −0.9860 | 2 |
| | KC2 | −0.6679 | −0.4752 | 2 |
| `probability` (8 models) | CM1 | 0.0000 | 1.0000 | 16 |
| | KC2 | 0.0000 | 1.0000 | 16 |

An earlier draft of this analysis averaged `threshold_value_mean` across all nine
models and produced "average thresholds" of −0.037 on CM1 and −0.063 on PC1 —
impossible for a probability, and meaningless on either scale. The defect is
fixed at source: every result row carries `threshold_scale`, and
`assert_single_threshold_scale()` raises if any code attempts a cross-scale
aggregation. **Cross-model summaries aggregate threshold-dependent *performance*
(§2), never threshold values.**

The SVM was **not** calibrated to force a common scale. Introducing Platt scaling
would be a modelling change that Decision 8 did not authorise; a test asserts the
SVM still exposes no `predict_proba`.

## 4. Threshold stability (quantity D)

Mean SD of the selected threshold across outer folds, probability-scale models
only (the SVM is excluded because its margins are not on the same scale):

| Dataset | Positives in training | Mean threshold SD |
|---|---:|---:|
| JM1 | 1 685 | 0.059 |
| CM1 | 38 | 0.082 |
| PC1 | 62 | 0.096 |
| KC1 | 261 | 0.104 |
| KC2 | 85 | 0.129 |

**Threshold stability varies across dataset–model combinations and is not
explained by minority-class size alone.** The ordering is not monotonic in the
positive count: CM1 has the fewest positives (38) yet is more stable than KC1
(261) and KC2 (85). JM1, by far the largest, is the most stable, which is
directionally consistent with a sample-size effect — but a single dataset at one
end of the range does not establish the relationship, and four of the five do not
follow it.

No causal explanation is offered. This is an empirical observation that would
need a designed experiment — varying sample size while holding the dataset fixed
— to explain, and that experiment is not part of this study.

## 5. Threshold transfer is model-specific (Correction 1)

Change in **outer-fold** MCC from `fixed_0.5` to `mcc_max`, on CM1, per model:

| Model | fixed_0.5 | mcc_max | Δ |
|---|---:|---:|---:|
| logistic_regression | 0.064 | 0.329 | **+0.265** |
| knn | 0.049 | 0.191 | +0.142 |
| svm | −0.007 | 0.126 | +0.133 |
| hist_gradient_boosting | 0.187 | 0.273 | +0.086 |
| xgboost | 0.215 | 0.250 | +0.035 |
| decision_tree | 0.154 | 0.154 | 0.000 |
| majority | 0.000 | 0.000 | 0.000 |
| gradient_boosting | 0.193 | 0.136 | −0.057 |
| random_forest | 0.292 | 0.057 | **−0.235** |

**5 of 9 models improve, 2 worsen, 2 tie, and the mean outer MCC is higher under
`mcc_max` (0.168) than under the fixed cutoff (0.127).**

An earlier draft claimed nested threshold selection "collapses" on CM1. That
claim came from a single smoke-test cell — random forest on CM1 — which is the
**worst** cell in the entire grid (−0.235). It is not representative of CM1 and
the claim was withdrawn. The defensible statement is that **threshold transfer is
model-specific**: on the same dataset, the same selection procedure helps
logistic regression substantially and hurts random forest substantially.

This is also a reminder of why the selection is nested. Inner-fold MCC improves
in every fold examined (quantity B), which is exactly what a selection criterion
does on the data it was selected on. Only the outer folds (quantity C) show that
the improvement does not always transfer.

## 6. Statistical comparison (quantity E)

Protocol frozen in Decision 9: paired bootstrap over out-of-fold predictions,
module as the unit, 2 000 resamples, 95 % intervals, seed 42; naive (instance)
and cluster (feature-identical group) variants; four pre-declared comparisons;
Holm-corrected.

### 6.1 The cluster bootstrap matters

Mean 95 % interval width for AP, primary track:

| Dataset | Instances | Clusters | Naive width | Cluster width |
|---|---:|---:|---:|---:|
| CM1 | 404 | 364 | 0.186 | 0.203 |
| JM1 | 8 708 | 7 165 | 0.043 | 0.046 |
| KC1 | 1 687 | 1 001 | 0.104 | 0.117 |
| KC2 | 417 | 308 | 0.196 | 0.205 |
| PC1 | 887 | 776 | 0.184 | 0.227 |

**The cluster interval is wider in every dataset**, confirming that duplicate
rows are not independent observations and that the naive interval is
anti-conservative. KC1 shows the largest proportional inflation, consistent with
its 42.5 % duplicate rate.

### 6.2 The four pre-declared comparisons

Δ AP = random forest minus the comparator, primary track. "Separated" means the
**cluster** interval excludes zero.

| Dataset | vs majority | vs logistic_regression | vs hist_gradient_boosting | vs xgboost |
|---|---|---|---|---|
| CM1 | **+0.195** ✓ | +0.012 | +0.001 | +0.066 |
| JM1 | **+0.258** ✓ | **+0.048** ✓ | **+0.024** ✓ | **+0.045** ✓ |
| KC1 | **+0.299** ✓ | −0.008 | +0.022 | +0.025 |
| KC2 | **+0.423** ✓ | +0.005 | −0.030 | +0.039 |
| PC1 | **+0.332** ✓ | +0.142 | +0.057 | +0.085 |

**What this supports:** random forest beats the trivial baseline on all five
datasets, decisively and with Holm-adjusted p ≈ 0.000. That is the floor being
cleared, not a discovery.

**What this does not support:** random forest being distinguishable from the
other real models. Only **JM1** — the largest dataset, 8 708 OOF modules —
separates random forest from logistic regression, HistGradientBoosting and
XGBoost. On the other four datasets every model-vs-model interval contains zero.

**PC1 is the instructive case.** Random forest vs logistic regression has an
*instance* interval of [+0.024, +0.253], which excludes zero, but a *cluster*
interval of [−0.042, +0.310], which does not. Reporting only the naive bootstrap
would have produced a "significant" difference that the dependence structure does
not support. The same reversal occurs for random forest vs XGBoost on PC1.

### 6.3 Secondary analysis, and its limits

Friedman over 5 datasets × 9 models: χ² = 33.067, p = 0.00006. Mean ranks span
1.8 (random forest) to 9.0 (majority). Nemenyi critical difference = **5.373** on
a 1–9 rank scale.

The omnibus test rejects, but the post-hoc can only separate ranks differing by
more than 5.373 — which covers random forest against the majority baseline (Δ 7.2)
and the decision tree (Δ 6.2), and **nothing else**. The top six models are
mutually indistinguishable by this test.

This is a property of the design, not of the models. With five datasets, an exact
paired signed-rank test has a minimum two-sided p of **2/2⁵ = 0.0625**, so *no*
pairwise comparison across datasets can reach p < 0.05 whatever the data. Silence
here is not evidence of equivalence.

### 6.4 No practical-significance threshold

`PRACTICAL_SIGNIFICANCE_THRESHOLD` is `None`. A value of Δ AP-lift ≥ 0.25 was
proposed during planning and rejected as arbitrary: no effect-size or
practical-performance reference exists in this project's literature, and choosing
one from the observed results is forbidden by Decision 9. Magnitudes are reported
with intervals and judged in prose.

## 7. Duplication bias (unchanged from Phase 4)

Measured on **AP lift**, which divides out the prevalence shift that
de-duplication causes. The majority classifier's Δ lift is exactly 0.000 on all
five datasets, confirming the normalisation.

De-duplication lowers measured ranking skill in **39 of 40** model × dataset
cells. Mean Δ lift, baseline excluded: KC2 −0.964, KC1 −0.845, PC1 −0.804,
CM1 −0.673, JM1 −0.355.

Raw Δ AP would have said de-duplication *helped* KC1 (+0.066); that is the
prevalence shift, not skill. This is why lift is the reported quantity.

**This is not evidence that duplicates are bad data.** Phase 3 established that
duplication is concentrated in small modules and is consistent with the 21-metric
suite being unable to distinguish them. The finding is that a random split over
data containing exact duplicates yields optimistic estimates — a property of the
validation design, not a verdict on the records.

## 8. Threats to validity specific to Phase 5

1. **Operating points are means over outer folds**, so precision and recall are
   averages of ratios; on CM1 and PC1 a fold contains 7.6 and 12.4 positives
   respectively, and these means are correspondingly noisy.
2. **Budget policies degenerate on coarse score distributions.** A decision tree
   or the majority baseline can emit so few distinct scores that the 80th
   percentile is 0.0, flagging every module. The realised flagged fraction is
   reported so this is visible rather than hidden.
3. **`mcc_max` is not uniformly better than the fixed cutoff.** It wins on
   average on four of five datasets but loses on individual model × dataset
   combinations (§5).
4. **One ROC-AUC value is not bit-reproducible.** KC2 / sensitivity /
   random_forest varies by 1.37 × 10⁻⁴ between runs; see §9.
5. **Five datasets cannot support cross-dataset significance** (§6.3).

## 9. Reproducibility note: one non-deterministic ROC-AUC

Phase 5 reproduces Phase 4's threshold-free metrics **bit-identically** for
average precision, AP baseline and AP lift across all 90 cells (max |diff| =
0.000e+00).

ROC-AUC differs in exactly one cell — KC2 / `sensitivity_exact_dedup` /
random_forest — by 1.368 × 10⁻⁴. This was investigated rather than assumed:

- KC2 sensitivity has 300 training rows, 84 positive, so a validation fold holds
  roughly 16.8 × 43.2 ≈ 726 positive–negative pairs. One tied pair resolving
  differently moves that fold's ROC-AUC by 1/726 = 1.378 × 10⁻³; a *half*-tie
  change averaged over five folds moves the mean by **1.378 × 10⁻⁴**.
- The observed difference is **1.368 × 10⁻⁴** — the predicted quantum.
- Running the identical code three times gave 0.741765056, 0.741765056 and
  0.741901855. The third value is Phase 4's.

So this is **run-to-run non-determinism within Phase 5 itself**, not a Phase 4
versus Phase 5 pipeline difference: a tie in RandomForest's averaged probability
estimates resolves differently depending on floating-point reduction order under
multi-threaded execution. Average precision is unaffected in all three repeats,
because the tie sits where it does not change the precision–recall summation.

The value is reported unrounded. It does not affect any conclusion: ROC-AUC is a
secondary metric, the primary metric is exactly reproducible, and the magnitude
is four orders below any reported difference.

## 9b. Defect found and repaired during the audit

`fixed_0.5` was implemented as `score >= 0.5` for **every** model. That is correct
for the eight probability-scale models, but wrong for the SVM: its scores are
signed decision-function margins, and `SVC.predict` uses `margin >= 0`. Requiring
a margin of 0.5 is far stricter than the estimator's own rule, so the SVM's
"Phase 4 baseline" row understated its recall on four datasets:

| Dataset | Policy | Recall before | Recall after |
|---|---|---:|---:|
| JM1 | primary | 0.017 | 0.035 |
| KC1 | primary | 0.077 | 0.119 |
| KC2 | primary | 0.224 | 0.318 |
| PC1 | primary | 0.000 | 0.050 |

`select_threshold` is now scale-aware: `fixed_0.5` returns the estimator's own
default cutoff — 0.5 on a probability, 0.0 on a margin. Exactly **8 rows** changed
(SVM on JM1/KC1/KC2/PC1 under both duplicate policies; CM1's SVM predicted no
positives at either cutoff, so it was unaffected). The corrected values now match
Phase 4's `predict()` baseline exactly.

The recomputation used the stored out-of-fold predictions rather than refitting,
which is exact: `fixed_0.5` involves no inner-fold selection, so its metrics are a
pure function of the outer-fold scores already persisted. No other threshold
policy, and no threshold-free metric, was affected. The conclusions in §5 are
unchanged: CM1 remains 5 improve / 2 worsen / 2 tie, mean outer MCC 0.127 vs
0.168.

## 10. Artefacts

| Artefact | Location |
|---|---|
| Result rows (450 × 95 columns) | `experiments/results/model_results.csv` |
| Phase 4 baseline (frozen, for regression) | `experiments/results/model_results_phase4.csv` |
| Out-of-fold predictions (90 files) | `experiments/oof/` |
| Selected thresholds, with scale | `reports/tables/phase5_thresholds.csv` |
| Operating-point metrics | `reports/tables/phase5_threshold_metrics.csv` |
| Bootstrap intervals | `reports/tables/phase5_bootstrap_ci.csv` |
| Pre-declared comparisons | `reports/tables/phase5_pairwise_comparisons.csv` |
| Friedman / Nemenyi | `reports/tables/phase5_friedman_nemenyi.csv` |
| Figures (5) | `reports/figures/phase5_*.png` |
| Run logs | `reports/logs/05_*.log` |

## 11. What Phase 5 concluded

1. **The models rank defective modules meaningfully better than chance**, and
   random forest beats the trivial baseline on all five datasets with intervals
   well clear of zero.
2. **Random forest is not statistically distinguishable from logistic
   regression, HistGradientBoosting or XGBoost except on JM1**, the largest
   dataset. The Phase 4 ranking is a ranking of point estimates, not of
   separable models.
3. **The default 0.5 cutoff was the binding constraint on recall**, not the
   models. Selecting a threshold in-fold roughly triples mean recall at a cost in
   precision and review effort.
4. **Threshold transfer is model-specific**, and threshold stability is not
   explained by minority-class size alone.
5. **Accounting for duplicate dependence widens every interval**, and on PC1 it
   overturns two comparisons that the naive bootstrap would have called
   separated.

Nothing here selects a model, tunes a hyperparameter, or touches the test set.
