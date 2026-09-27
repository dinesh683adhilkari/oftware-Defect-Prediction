# Phase 9 Methodology Freeze — Cross-Project Evaluation

**Status: FROZEN. The Phase 9 experiment has not been run and no Phase 9 script
exists.**

| | |
|---|---|
| **Decision** | 13 — Cross-project evaluation |
| **Research question** | RQ5 — how well do models trained on one software project generalise to another? |
| **Frozen on** | 2026-09-27 |
| **Approved by** | Researcher (project supervisor of record) |
| **Rulings incorporated** | Items 5, 7 and 12 of the Decision 13 review checklist |
| **Evidence base** | [`phase7_tuning_analysis.md`](../phase7_tuning_analysis.md), [`phase8_feature_selection.md`](../phase8_feature_selection.md), [`phase3_methodology_freeze.md`](phase3_methodology_freeze.md) |
| **Machine-readable form** | [`src/sdp/policy.py`](../../src/sdp/policy.py) (`DECISIONS[13]`, Decision 13 constants) |
| **Enforced by** | `tests/test_phase9_cross_project.py` *(to be written at preflight)* |

As in Phases 3 and 6–8, this decision is recorded in prose here, as constants in
`sdp.policy`, and as assertions in the test suite, so that the written protocol
and the executed protocol cannot drift apart.

---

## 1. Purpose

RQ5 is the only research question with no evidence. Every AP reported in Phases
4–8 describes a model predicting modules from the project it was trained on.
Phase 9 asks what happens when it is not.

It is also the last question answerable without breaking the seal, which is why
it precedes Phase 10 (explainability) and Phase 11 (selection + the single test
evaluation).

---

## 2. Phase order (frozen)

| Phase | Content | Research question |
|---|---|---|
| **9** | **Cross-project evaluation** | **RQ5** |
| 10 | Explainability | RQ4 |
| 11 | Final model selection + **the single sealed-test evaluation** | — |

This sequence is frozen and does not move. It matches the Phase 1 research
skeleton (`research_report.md` §13 Explainability → Phase 10; §14 Cross-Project
Evaluation → Phase 9) and the seal protocol stated in
`phase4_modelling_report.md` and in `evaluate_on_test`'s docstring: *the protocol
permits exactly one test evaluation, for the selected model.*

---

## 3. Transfer structure

**All 20 ordered source → target pairs** A → B where A ≠ B, over the five
primary datasets. Self-transfer is excluded: A → A is not a transfer, and the
within-project arm is supplied by the existing Phase 7 out-of-fold artefacts.

Dataset pairs are **not** selected post hoc. The full matrix is run because the
Phase 2 schema harmonisation was performed specifically to make it legitimate —
`datasets.py` records that sourcing CM1 from the MDP mirror and the rest from
OpenML yields *"one coherent 21-metric schema across all five datasets, which is
what makes the RQ5 cross-project matrix legitimate rather than a forced merge"*,
and `test_all_primary_datasets_share_one_schema` enforces it.

**The D″ datasets are excluded.** Decision 3 makes them sensitivity/reference
only, and KC2 has no D″ counterpart, so a D″ matrix would cover four datasets
rather than five.

| | |
|---|---:|
| Ordered pairs | **20** |
| × 6 confirmatory models | 120 |
| × 2 duplicate policies | **240 transfer evaluations** |
| Distinct source models fitted | **60** (5 sources × 6 models × 2 policies) |

---

## 4. Duplicate policies

Both tracks run independently and in parallel, exactly as in Phases 4–8:
`primary_all_rows` throughout, and `sensitivity_exact_dedup` throughout.

**`assert_policies_match(source, target)` is called on every transfer** and
raises unless the two policies are identical. Its rationale, frozen with
Decision 1: training on a primary-track source and testing on a
sensitivity-track target would confound the transfer effect with the
duplicate-policy effect, because the two populations differ in size, class
balance and module-size distribution — the comparison would measure both at once
and separate neither.

The two policies are **never mixed within a transfer pair**.

---

## 5. Models

The **six confirmatory models**, all with **`balancing = none`**:

`random_forest`, `hist_gradient_boosting`, `logistic_regression`,
`gradient_boosting`, `xgboost`, `svm`.

**`hist_gradient_boosting + smote` is excluded.** Decision 11 marked it
exploratory; Phase 7 measured mean ΔAP −0.0157 with 1 of 10 cells improved — the
worst of any candidate. It failed the test it was carried to take.

**No final model is selected in Phase 9.** Phase 7's `xgboost` and
`random_forest` advantage was Holm-significant on JM1 only; narrowing Phase 9 to
those would be post-hoc model hunting and would pre-empt Phase 11.

---

## 6. Features

**`all_21_features`.** No mutual-information selection is performed in Phase 9.

Decision 12 and Phase 8 settled this: across 120 pre-declared contrasts, **zero**
favoured a reduced feature set after Holm correction and **nine** favoured the
full set. Re-opening it here would re-litigate a closed question.

---

## 7. Source-side training

For each (source A, model, duplicate policy):

1. Use **A's training partition only**. A's test rows are never read.
2. Run 5-fold inner CV **inside A's training partition**
   (`StratifiedKFold(5, shuffle=True, random_state=43)`).
3. Use the **frozen Phase 7 search spaces**, fingerprint `00f3574d994d40ea`.
4. Select the configuration with the **highest mean inner-fold AP**.
5. Break ties by the frozen deterministic rule: **earliest candidate wins**.
6. Refit that configuration on **all of A's training partition**.

**Why re-tune rather than reuse Phase 7's configurations.** Phase 7 selected one
configuration per *outer fold* — five per cell — and Decision 11 forbids
collapsing them into a global choice. Here the model's training side is A's whole
training partition, so a single inner CV inside it is the faithful analogue: a
new fit under the same rule, not a collapse of Phase 7's five.

**Nothing from the target may enter this stage.** The target dataset is not
loaded during the source search or fit.

---

## 8. Target evaluation partition — **ruling recorded**

**Approved ruling (checklist item 7): evaluate on B's TRAINING partition only.**

`B.X_test` and `B.y_test` are **never read in Phase 9**. The sealed test
partitions are reserved exclusively for Phase 11.

Three reasons, recorded so the choice is auditable:

1. **The seal is a one-shot resource.** The protocol permits exactly one test
   evaluation, for the selected model. Evaluating target test partitions here
   would mean 20 pair-level test evaluations per policy before Phase 11's single
   permitted one.
2. **It is the only option that permits a paired contrast.** The within-project
   out-of-fold artefacts cover **every training row exactly once** — verified on
   CM1 (404/404) and JM1 (8,708/8,708). A source model scoring all of B's
   training rows therefore produces a vector row-aligned with B's existing
   within-project OOF, which is what makes the primary estimand a paired
   comparison on identical observations. Against B's test partition no pairing
   exists, because B has no within-project test result and cannot have one
   before Phase 11.
3. **Sample size.** Target test partitions run as small as 75 rows (KC2
   sensitivity); the training partitions are four times larger, where power is
   already the binding constraint.

**Acknowledged limitation.** B's training rows informed shared methodology
decisions in Phases 3–8 (thresholds, balancing, search spaces, feature
configurations), so the transfer estimate inherits the same mild methodological
optimism as every within-project cross-validation number in this study. It is
consistent with the rest of the work rather than new, and it is stated rather
than hidden. What B's training rows never did is train *this* model, which saw
only A.

---

## 9. Preprocessing and adaptation

The source pipeline's preprocessing is fitted on **A's training partition** and
applied **unchanged** to B. This includes the median imputer and the
`RobustScaler` where the model requires it.

**Forbidden:** refitting any preprocessing step on B; target-side normalisation,
recalibration or domain adaptation; target-side feature selection; any use of B's
feature statistics.

This is deliberate and is part of the quantity being measured. Phase 3 documented
large between-dataset differences in module-size distribution, so a source-fitted
scaler will be miscalibrated on the target. That miscalibration **is** part of
the transfer penalty a practitioner would experience when deploying A's model on
a new project. Correcting it would answer a different research question — domain
adaptation — which is not in the frozen design.

---

## 10. Primary estimand

> **ΔAP_transfer = AP(A→B) − AP(within-B)**

- `AP(A→B)` — pooled average precision of the source-trained model over **all of
  B's training rows**.
- `AP(within-B)` — the existing within-project out-of-fold AP for the **same**
  target dataset, model and duplicate policy, on the **same** observations,
  read from `experiments/oof_tuned/`.

**Pairing is verified before every contrast** on `row_index`, `outer_fold` and
`y_true`. A mismatch stops the run; it does not produce a contrast.

`outer_fold` is carried from the within-project artefact. The transfer
predictions come from a single source model and have no target-side fold
structure of their own; the column is retained for alignment checking and for
cluster construction, not as a variance stratum.

**Transfer AP is never compared against a different target partition.**

---

## 11. Metrics

**Primary: pooled average precision**, computed by the existing
`average_precision_from_oof`. No new AP estimator is introduced.

**Secondary — required:** **AP-lift = AP ÷ target prevalence**. Target prevalence
ranges from 6.99% (PC1 primary) to 28.00% (KC2 sensitivity), so raw AP is not
comparable across targets. Any statement comparing different targets is made in
lift or in sign, never in raw AP.

**Secondary — descriptive only:** ROC-AUC, MCC, F1, precision, recall,
specificity, at the five frozen threshold policies. Thresholds are selected from
**source inner-fold scores only**; no target information enters threshold
selection. **Thresholded metrics are never used to select or rank anything**
(Decision 8).

**Evaluation unit:** one AP per (source, target, model, policy), computed from
observation-level scores.

---

## 12. Statistical analysis

The existing machinery is reused; no parallel implementation is created.

| Element | Frozen value |
|---|---|
| Functions | `average_precision_from_oof`, `paired_bootstrap_difference`, `_cluster_key`, `holm_adjust` |
| Resamples | **2,000** |
| Confidence level | **95% percentile** |
| Seed | **42** |
| Primary interval | **Cluster bootstrap** over feature-identical groups |
| Secondary interval | **Module-level** bootstrap |
| Correction | **Holm within family** |
| Practical-significance cutoff | **None** |
| BH-FDR | **Not used** |

**Cluster construction.** Clusters are computed over the **target's** 21
canonical features on the **target's training partition**, using `_cluster_key`
exactly as in Phases 5–8. Non-independence is a property of the data being
scored, so the target defines the clusters. The preflight verifies that
target-side — not source-side — cluster identifiers are used, and that cluster
ids align with the rows being resampled.

### Holm family — **ruling recorded**

**Approved ruling (checklist item 12): target × duplicate_policy.**

| | |
|---|---:|
| Families | **10** (5 target datasets × 2 policies) |
| Comparisons per family | **24** (4 source projects × 6 confirmatory models) |
| **m** | **24** |
| Total confirmatory contrasts | **240** |

The family shape matches Decisions 10–12. The family is keyed on the **target**
because the estimand is a property of the target: every contrast in a family is
measured on the same target rows against the same within-project reference.

**m = 24 is strict and is accepted in advance.** With Phase 8's m = 12 already
yielding few survivors, this correction may leave Phase 9 underpowered on the
smaller datasets. That limitation is recorded here, before the run, and is not
grounds for relaxing the correction afterwards. The family structure will not be
changed after seeing results, and no more permissive correction will be
substituted.

---

## 13. Expected experiment size

| | |
|---|---:|
| Transfer evaluations | **240** |
| Distinct source models fitted | **60** |
| Rough fit estimate | **~3,360** |

A fitted source model is reused for all four of its targets. Re-fitting per
target would be both wasteful and wrong: the model does not depend on the target,
and refitting would invite target information into the fit.

**The fit count is NOT frozen.** ~3,360 is an estimate from
(n_candidates × 5 + 1) per source × model × policy, and the runtime is unknown.
Both are to be measured at preflight. A projection made from sampled fits
underestimated Phase 7's cost by a factor of fifteen; no runtime claim will be
made in this phase until it is measured.

---

## 14. Artefact isolation

Phase 9 writes tuned transfer scores to a **fourth** directory:

```
experiments/oof_cross_project/
```

**Never written to:** `experiments/oof/` (340 files),
`experiments/oof_tuned/` (70), `experiments/oof_feature_selection/` (120),
`data/raw/`.

Each is reached by its own function. The writer refuses any path resolving under
an earlier phase's directory, and the runner compares all three protected
listings before and after the grid and aborts on any change. This pattern exists
because Phase 6 lost two artefacts to a filename collision and a third to a test
that deleted what it had written.

Filenames must encode source, target, model and policy to prevent collisions.

---

## 15. Test-set protection

**Phase 9 has zero access to sealed test partitions.**

- No Phase 9 code path reads `split.X_test` or `split.y_test`, for source or
  target.
- No `test_*` prediction column is generated; every result row carries
  `test_evaluated = False` and NaN `test_*`, enforced by the existing
  `validate_results_frame` guard.
- Out-of-fold row indices are asserted to address the target's **training**
  partition only.
- The implementation must make accidental test access structurally difficult,
  not merely absent — verified at preflight by an explicit test.

All ten test partitions remain unread, so Phase 11 retains its single permitted
evaluation.

---

## 16. What Decision 13 forbids

1. Reading any sealed test partition, source-side or target-side.
2. Using target labels, target feature statistics or target scores in source
   training, hyperparameter selection, threshold selection or model selection.
3. Refitting preprocessing on the target; target-side normalisation,
   recalibration, domain adaptation or feature selection.
4. Mixing duplicate policies within a transfer pair.
5. Self-transfer pairs, or post-hoc selection of dataset pairs.
6. Re-running mutual-information feature selection.
7. Including `hist_gradient_boosting + smote`, or any model outside the six.
8. Collapsing per-fold or per-source selections into one global configuration.
9. Changing the Holm family or m after seeing results; BH-FDR; any
   practical-significance cutoff.
10. Selecting a final model; evaluating the sealed test set; explainability
    analysis; feature engineering.
11. Overwriting any Phase 4–8 artefact.
12. Claiming a fit count or runtime before it is measured.

---

## 17. Preflight requirements

The full grid is not authorised until preflight verifies all nineteen:

| # | Check |
|---|---|
| 1 | Source/target duplicate policies match on every pair |
| 2 | No target information enters source tuning (leakage demonstration) |
| 3 | Preprocessing fitted only on the source partition |
| 4 | Evaluation uses B's training partition |
| 5 | B's test partition is never accessed |
| 6 | 21-feature canonical schema, correct order |
| 7 | Exactly the six confirmatory models |
| 8 | No SMOTE anywhere |
| 9 | Frozen Phase 7 search spaces (`00f3574d994d40ea`) |
| 10 | AP computed by the existing implementation |
| 11 | Row alignment against within-B out-of-fold on `row_index`/`outer_fold`/`y_true` |
| 12 | Target-side cluster construction, aligned to the resampled rows |
| 13 | Holm family assignment: 10 families of 24 |
| 14 | Artefact isolation from all three earlier directories |
| 15 | Deterministic seed handling; a re-run reproduces the selection |
| 16 | One smoke source → target cell, end to end |
| 17 | Output schema matches the `ExperimentRecord` convention |
| 18 | **Measured** runtime and fit count on the smoke cell |
| 19 | A source model is fitted once and reused for all four of its targets |

---

## 18. Ruling record

| Item | Ruling | Status |
|---|---|---|
| 5 — Source training data | A's training partition only | **Approved** |
| 7 — Target evaluation partition | B's training partition only; test partitions untouched | **Approved** |
| 12 — Holm correction | Target × duplicate_policy, 10 families, m = 24 | **Approved** |

No methodological item among the approved rulings remains open.
