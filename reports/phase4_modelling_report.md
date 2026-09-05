# Phase 4 — Modelling Report (cross-validation grid)

**Status: complete.** 90/90 configurations succeeded, 153 s wall time, zero
failures. `data/raw/` verified byte-identical before and after the run.

**The test set was never unsealed.** No model has been selected — tuning is
Phase 7, selection Phase 11 — and the protocol permits exactly one test
evaluation, for the selected model. Every result row therefore carries
cross-validation metrics and `NaN` `test_*` columns with `test_evaluated=False`,
asserted by `tests/test_metrics.py::TestResultsTable::test_the_test_set_was_never_unsealed`.

Regenerate:

```bash
python scripts/04_run_experiments.py --smoke      # one cell, end to end
python scripts/04_run_experiments.py --estimate   # time the grid first
python scripts/04_run_experiments.py              # the full grid
python scripts/04_summarise_results.py            # tables and figures
```

---

## 1. Experiment matrix

| Axis | Values | n |
|---|---|---|
| Dataset | CM1, JM1, KC1, KC2, PC1 | 5 |
| Duplicate policy | `primary_all_rows`, `sensitivity_exact_dedup` | 2 |
| Model | majority, logistic_regression, decision_tree, random_forest, gradient_boosting, hist_gradient_boosting, xgboost, svm, knn | 9 |
| Balancing | `none` | 1 |
| Feature config | `all_21_features` | 1 |
| **Total** | | **90** |

Balancing is fixed at `none`: the frozen phase plan introduces imbalance-aware
methods in Phase 6, and the study's baseline rule requires an unbalanced
reference first. Feature selection is Phase 8. Both axes are already columns in
the results schema, so those phases add rows rather than changing the table.

Protocol per cell: apply the duplicate policy → stratified 80/20 split at
seed 42 → seal the test set → `StratifiedKFold(n_splits=5, shuffle=True,
random_state=42)` on the training portion → fit the whole pipeline inside each
fold.

## 2. Train/test contamination

Decisions 1 and 2 deliberately retain exact duplicates (primary track) and
conflicting labels (both tracks). The consequence is measurable and is reported
beside every result.

| Dataset | Policy | n_train | n_test | Test rows with a training twin | Same label (memorisable) | Conflicting label (unlearnable) |
|---|---|---:|---:|---:|---:|---:|
| CM1 | primary | 404 | 101 | 8.91 % | 8.91 % | 0.00 % |
| CM1 | sensitivity | 364 | 92 | **0.00 %** | 0.00 % | 0.00 % |
| JM1 | primary | 8,708 | 2,177 | 23.01 % | 21.59 % | 8.13 % |
| JM1 | sensitivity | 7,129 | 1,783 | 2.19 % | **0.00 %** | 2.19 % |
| KC1 | primary | 1,687 | 422 | **53.55 %** | 52.13 % | 11.85 % |
| KC1 | sensitivity | 969 | 243 | 4.53 % | **0.00 %** | 4.53 % |
| KC2 | primary | 417 | 105 | 40.95 % | 39.05 % | 17.14 % |
| KC2 | sensitivity | 300 | 75 | 2.67 % | **0.00 %** | 2.67 % |
| PC1 | primary | 887 | 222 | 21.17 % | 20.72 % | 0.90 % |
| PC1 | sensitivity | 763 | 191 | **0.00 %** | 0.00 % | 0.00 % |

**More than half of KC1's test set has a feature-identical twin in its training
set**, and 52.13 % of the test set carries the *same* label as that twin — the
model can memorise the answer.

The sensitivity column is a correctness check on the whole design: memorisable
overlap falls to **exactly 0.00 % on all five datasets**, because exact
duplicates are what was removed, while contradictory overlap survives at
0.00–4.53 % — exactly as Decision 2 requires, since conflict groups are retained
in both tracks and are then the *only* remaining source of twinning.

## 3. Model comparison (primary track)

Cross-validated average precision, 5 folds on the training portion. The no-skill
row is the dataset's defect prevalence — a random ranker's expected AP.

| Model | CM1 | JM1 | KC1 | KC2 | PC1 |
|---|---:|---:|---:|---:|---:|
| *no-skill baseline* | *0.0940* | *0.1935* | *0.1547* | *0.2038* | *0.0699* |
| majority | 0.0940 | 0.1935 | 0.1547 | 0.2038 | 0.0699 |
| logistic_regression | 0.3363 | 0.4060 | **0.4772** | 0.6612 | 0.2778 |
| decision_tree | 0.1466 | 0.2606 | 0.2462 | 0.3999 | 0.1742 |
| **random_forest** | **0.3658** | **0.4529** | 0.4705 | 0.6504 | **0.4163** |
| gradient_boosting | 0.3006 | 0.4129 | 0.4697 | 0.6324 | 0.3716 |
| hist_gradient_boosting | 0.3466 | 0.4313 | 0.4442 | 0.6528 | 0.3842 |
| xgboost | 0.2902 | 0.4083 | 0.4405 | 0.6124 | 0.3593 |
| svm | 0.2232 | 0.3685 | 0.4074 | **0.6629** | 0.3056 |
| knn | 0.1739 | 0.3432 | 0.3403 | 0.5907 | 0.2732 |

The majority row reproduces the no-skill baseline to four decimal places on every
dataset. That is not a coincidence — a constant classifier's AP *is* the
prevalence — and it is the arithmetic check that the metric is being computed
correctly.

### Ranking across datasets

| Model | Mean rank | Best on | Mean AP | Mean AP lift | Mean F1 | Mean recall | Mean MCC | Mean accuracy | Mean fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest | **1.8** | 3 | 0.4712 | 3.67× | 0.3701 | 0.2800 | **0.3499** | 0.8732 | 4.05 |
| hist_gradient_boosting | 2.6 | 0 | 0.4518 | 3.49× | 0.3651 | 0.3003 | 0.3171 | 0.8654 | 1.08 |
| logistic_regression | 3.4 | 1 | 0.4317 | 3.19× | 0.2470 | 0.1812 | 0.2278 | 0.8661 | 0.54 |
| gradient_boosting | 3.6 | 0 | 0.4374 | 3.36× | 0.3271 | 0.2578 | 0.2882 | 0.8644 | 3.02 |
| xgboost | 4.8 | 0 | 0.4221 | 3.24× | **0.3875** | **0.3273** | 0.3228 | 0.8610 | 1.16 |
| svm | 4.8 | 1 | 0.3935 | 2.90× | 0.1567 | 0.1043 | 0.1718 | 0.8677 | 1.64 |
| knn | 7.0 | 0 | 0.3443 | 2.51× | 0.3208 | 0.2546 | 0.2731 | 0.8635 | 0.07 |
| decision_tree | 8.0 | 0 | 0.2455 | 1.79× | 0.3765 | 0.3760 | 0.2742 | 0.8260 | 0.15 |
| majority | 9.0 | 0 | 0.1432 | **1.00×** | 0.0000 | 0.0000 | 0.0000 | 0.8568 | 0.04 |

**No selection has been made.** This ranking is CV evidence for Phase 11 to act
on after tuning, not a decision.

## 4. Findings

**4.1 Accuracy is not merely a weak metric here — it is actively misleading.**
The majority classifier scores **0.8568 mean accuracy, above the decision tree's
0.8260**, while achieving zero recall, zero F1 and zero MCC. A study ranking
these models on accuracy would place a model that detects nothing above a model
that detects something. See `reports/figures/phase4_metric_disagreement.png`.

**4.2 Models do learn a real signal, but a modest one.** AP lift ranges from
1.79× (decision tree) to 3.67× (random forest) over the no-skill baseline. This
is genuine ranking ability, and it is far from the near-perfect performance
sometimes reported on these datasets.

**4.3 Complexity does not buy accuracy.** Random forest leads, but **logistic
regression ranks 3rd of 9 and is the single best model on KC1** — ahead of
XGBoost, gradient boosting and the SVM — at roughly one-eighth of random
forest's fit time. XGBoost ranks 5th on AP. The unpruned decision tree ranks 8th
of 9, barely above the trivial baseline. The brief's warning against assuming a
complex model is better is borne out.

**4.4 The metrics disagree, and the disagreement is informative.** XGBoost has
the best mean F1 (0.3875) and best mean recall (0.3273) while ranking only 5th on
AP; the SVM ranks 4th on AP but has the worst recall of any non-trivial model
(0.1043) and on CM1 predicts no positives at all. AP measures ranking quality
across all thresholds; F1 and recall measure one arbitrary threshold (0.5). With
no balancing, that default threshold is badly mismatched to a 6.94–20.50 %
positive class — which is precisely the gap Phase 6 exists to close.

**4.5 Recall is poor everywhere.** The best mean recall is 0.3760 (decision tree,
which achieves it by being indiscriminate). For a defect predictor whose purpose
is to direct review effort, missing two-thirds of defective modules is a serious
practical limitation. This is the strongest argument for the Phase 6 imbalance
work and for threshold selection rather than accepting 0.5.

## 5. Duplication bias — what the dual track measured

**Measured on AP *lift*, not raw AP.** De-duplication raises the positive-class
prevalence (KC1: 15.47 % → 26.01 %), and AP's no-skill baseline *is* the
prevalence, so raw ΔAP mixes the leakage effect with a baseline shift. The
majority classifier demonstrates the problem: it learns nothing, yet its raw ΔAP
is positive on all five datasets (+0.0035 to +0.1053) purely because prevalence
rose. Lift divides AP by its own baseline, so the majority row becomes exactly
0.000 everywhere and what remains is the change in genuine ranking skill.

Change in AP lift when exact duplicates are removed:

| Model | CM1 | JM1 | KC1 | KC2 | PC1 |
|---|---:|---:|---:|---:|---:|
| majority | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| logistic_regression | −0.714 | −0.247 | −1.041 | −0.912 | +0.443 |
| decision_tree | −0.390 | −0.208 | −0.356 | −0.679 | −0.772 |
| random_forest | −1.535 | −0.604 | −1.083 | −1.033 | −1.586 |
| gradient_boosting | −0.749 | −0.316 | −1.044 | −1.033 | −0.526 |
| hist_gradient_boosting | −1.199 | −0.442 | −0.847 | −1.184 | −1.585 |
| xgboost | −0.462 | −0.465 | −0.881 | −0.927 | −0.913 |
| svm | −0.084 | −0.214 | −0.807 | −0.918 | −0.152 |
| knn | −0.250 | −0.341 | −0.697 | −1.023 | −1.343 |

Mean per dataset, baseline excluded: **KC2 −0.964, KC1 −0.845, PC1 −0.804,
CM1 −0.673, JM1 −0.355.**

**Removing exact duplicates lowers measured skill in 39 of 40 model × dataset
cells.** The single exception is logistic regression on PC1 (+0.443).

This is the number the dual track was designed to produce, and it answers the
question the design was built around: **a material part of the apparent
performance on the unmodified data is attributable to duplicate rows spanning the
train/test boundary.** Random forest loses 1.0–1.6 lift points on three of five
datasets — roughly a quarter to a third of its apparent skill.

Two honest qualifications:

- The comparison is between two *populations*, not two measurements of one. The
  de-duplicated data has a higher prevalence and a larger median module (Phase 3,
  §10), so the loss of lift is not purely a leakage correction.
- The ordering across datasets is broadly consistent with the contamination
  table (KC2 and KC1, with the highest memorisable overlap, lose the most; JM1,
  with the lowest, loses the least), but with five datasets this is a
  suggestive pattern, not a demonstrated relationship.

## 6. Artefacts

| Artefact | Location |
|---|---|
| Result rows (90 × 89 columns) | `experiments/results/model_results.csv` |
| Split contamination | `reports/tables/split_contamination.csv` |
| Model comparison | `reports/tables/phase4_model_comparison.csv` |
| Model ranking | `reports/tables/phase4_model_ranking.csv` |
| Duplication bias | `reports/tables/phase4_policy_effect.csv` |
| Figures | `reports/figures/phase4_{model_comparison,policy_effect,metric_disagreement}.png` |
| Run log | `reports/logs/04_run_experiments.log` |

Every row carries: dataset, duplicate_policy, model, balancing, feature_config,
seed, CV scheme, preprocessing string, sample and defect counts for train and
test, the contamination measures, per-fold mean and SD for all 18 metrics, fit
and score times, `sdp_version` and `methodology_frozen_on`.

## 7. Methodological notes and open questions

1. **Threshold policy is unresolved.** All F1/recall/precision/MCC figures use
   the estimators' default 0.5 threshold, which is arbitrary under this
   imbalance. AP and ROC-AUC are threshold-free and unaffected. Whether to select
   a threshold — and on what criterion — is a decision for Phase 6/7 and is not
   covered by the current freeze.
2. **The SVM predicts no positives on CM1** (recall 0.000, MCC −0.007) yet has an
   AP of 0.2232, i.e. 2.35× baseline. It ranks defective modules better than
   chance while never crossing its own decision threshold. Reported as measured;
   it is a threshold artefact, not a failure of the run.
3. **Fold-level SD is dispersion, not standard error.** CV folds share training
   data, so the fold estimates are not independent; the reported SD describes the
   spread observed, and treating it as a standard error would understate
   uncertainty. Formal comparison with a paired test is a later phase.
4. **My runtime estimate was wrong by 5.7×** — 14.6 min predicted, 2.6 min
   actual. The cost exponents in `04_run_experiments.py` are too pessimistic for
   the tree ensembles. Harmless here, but the estimator should not be trusted for
   planning Phase 6/7, which multiply the grid.

**Nothing in this phase amended the frozen methodology.** All seven decisions
were applied as written.
