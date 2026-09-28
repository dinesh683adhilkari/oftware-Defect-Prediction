# Phase 10 Methodology Freeze — Explainability

**Status: FROZEN. The full 60-cell Phase 10 run has not been executed.**

| | |
|---|---|
| **Decision** | 14 — Explainability |
| **Research question** | RQ4 — which software metrics are most influential in predicting defects? |
| **Frozen on** | 2026-09-28 |
| **Approved by** | Researcher (project supervisor of record) |
| **Rulings incorporated** | D1–D4 and B1 (beeswarm scope) |
| **Machine-readable form** | [`src/sdp/policy.py`](../../src/sdp/policy.py) (`DECISIONS[13]`, Decision 14 constants), [`src/sdp/explainability.py`](../../src/sdp/explainability.py) |
| **Enforced by** | [`tests/test_phase10_explainability.py`](../../tests/test_phase10_explainability.py) |
| **Design fingerprint** | `f6f8e3e2ca6f43bb…` (SHA-256) |

---

## 1. Purpose and RQ4

RQ4 asks **which software metrics are most influential in predicting defects.**
Phases 4–9 measured how well models predict; none asked what they predict
*from*. Phase 10 answers that with SHAP attributions over the 21 canonical
metrics.

The question is about **metrics**, not about one model. That is why all six
confirmatory models are explained rather than a subset: answering from a single
model would confound the metric question with an arbitrary model choice.

## 2. Phase order (frozen)

| Phase | Content | RQ |
|---|---|---|
| 9 | Cross-project evaluation | RQ5 |
| **10** | **Explainability** | **RQ4** |
| 11 | Final model selection + **the single sealed-test evaluation** | — |

This sequence does not move. Phase 10 precedes selection, so it cannot explain
"the final model" — that model does not exist yet, and using Phase 10 to
identify it would invert the order and breach the firewall in §11.

## 3. Frozen inputs from Decisions 1–13

Seed 42; the 80/20 stratified split; both duplicate policies (Decision 1); the
21 canonical features (Decision 6); `balancing = none` (Decision 10, and Phase
6's 0/250 result); `all_21_features` (Decision 12, and Phase 8's 0/120 result);
the six confirmatory models; the frozen Phase 7 search spaces
(`00f3574d994d40ea`); `score_scale("svm") = decision_function` (Decision 8);
the sealed test partitions, reserved for Phase 11's single evaluation.

## 4. Decision 14 — D1 to D4

**D1 — the fitted model.** One deployable model per cell: inner 5-fold CV over
the **training partition only** using the frozen Phase 7 search spaces,
selection by highest mean inner-fold AP with the earliest-candidate tie-break,
then a **single refit on the complete training partition**. The five Phase 7
outer-fold models are excluded (there are five per cell and Decision 11 forbids
collapsing them); library defaults are excluded (the study does not carry them);
a Phase 11 final model is excluded (it does not exist yet). **No fitted model is
persisted to `models/`.**

Implementation delegates to `cross_project.fit_source_model`, which was
inspected and confirmed to perform exactly those six steps, wrapped as
`fit_explainability_model` so the intent reads as explainability rather than
transfer. No target-side or transfer logic is involved.

**D2 — the explained observations.** Train-fitted and train-explained. SHAP is
computed on observations from the same training partition the model was fitted
on. No out-of-fold, validation or sealed-test SHAP.

> **Stated limitation.** This is an **in-sample** description of what the fitted
> model uses. It may reflect patterns the model memorised — KC1's primary track
> is 42.5% exact duplicates — and it is **not an unbiased estimate of
> generalisation**. It is not reported as one.

**D3 — sampling.** Explained sample: class-stratified `min(n_train, 500)` at
seed 42, depending on (dataset, policy, seed) and **not on the model**, so all
six models in a cell are explained on identical observations. Background: 100
class-stratified training rows at seed 42.

| Dataset | Track | n_train | explained | cap binds |
|---|---|---:|---:|---|
| CM1 | primary / sensitivity | 404 / 364 | 404 / 364 | no |
| JM1 | primary / sensitivity | 8,708 / 7,129 | 500 / 500 | yes |
| KC1 | primary / sensitivity | 1,687 / 969 | 500 / 500 | yes |
| KC2 | primary / sensitivity | 417 / 300 | 417 / 300 | no |
| PC1 | primary / sensitivity | 887 / 763 | 500 / 500 | yes |

Stratification uses proportional allocation with a floor of one row per class.
Minimum positives in an explained sample: **35** (PC1 primary).

> **Recorded note.** PC1 has a minimum of **7 positive observations** in the
> 100-row class-stratified background sample on both duplicate-policy tracks.
> This is accepted as a limitation of the frozen background design and is not
> designed around.

**D4 — raw artefacts.** One compressed `.npz` per cell under
`experiments/explainability/`, **60 in total**, each containing `shap_values`,
`row_index`, `feature_names`, `X_explained`, plus `background_index`,
`dataset`, `duplicate_policy`, `model`, `explainer`, `seed`, `design_sha256`,
`shap_version` and `test_evaluated=False`. No fitted model object is stored.

## 5. Explainer mapping and probe evidence

| Model | Explainer | Probe (CM1, 40 rows, 50 background) |
|---|---|---|
| `random_forest` | **TreeExplainer** | 0.16 s — returns **3-D `(40, 21, 2)`** |
| `hist_gradient_boosting` | **TreeExplainer** | 0.04 s |
| `gradient_boosting` | **TreeExplainer** | 0.01 s |
| `xgboost` | **TreeExplainer** | 0.05 s |
| `logistic_regression` | **LinearExplainer** | 0.00 s |
| `svm` | **PermutationExplainer** | 15.74 s — TreeExplainer **and** LinearExplainer both raise `InvalidModelError` |

The SVM entry is not a preference. Both exact explainers reject the configured
`SVC`, so a model-agnostic explainer is the only option.

**An explainer is never substituted silently.** A configured explainer that
fails raises `ExplainabilityError`; it is not swapped for one that works, because
that would change the methodology without changing this document and would make
the SVM's margin-scale attributions look like the tree models'.

**Output handling.** `random_forest` verifiably returns per-class `(n, 21, 2)`
while the other tree models return `(n, 21)`. The positive-class slice (index 1)
is taken from any per-class result; a list of per-class arrays is handled too.
Every final matrix is validated as `(n_explained, 21)`, finite, in canonical
order. Anything else raises — no unexpected output is reshaped into something
plausible.

## 6. Preprocessing and feature names

Pipelines are `impute → model` for the four tree models and
`impute → scale → model` for `logistic_regression` and `svm`.

**SHAP explains the fitted estimator, not the pipeline.** The fitted prefix is
applied to the explanation and background data first, and the bare estimator is
handed to the explainer. Passing a pipeline would force the model-agnostic path
even for a tree and would attribute to pipeline inputs rather than to the
estimator's own features.

Median imputation neither reorders nor drops columns, so the estimator sees the
21 canonical features in canonical order. For the two scaled models it sees
RobustScaler-transformed values — but **RobustScaler is affine per feature, so
the attribution to feature *j* is the same number either way**; only the *value*
axis of a dependence plot would need original units. `CANONICAL_FEATURES` is the
sole authority on names and order. **No feature mapping is invented. No feature
selection and no SMOTE enters a confirmatory cell.**

## 7. Global importance

Per cell, for each of the 21 features:

- `mean_absolute_shap` = mean(|SHAP|) — the primary quantity
- `normalized_importance` = mean|SHAP|ⱼ ÷ Σ mean|SHAP| — sums to 1 within tolerance
- `signed_mean_shap` = mean(SHAP) — direction
- `rank` — within-cell, 1 = most important, ties broken by canonical order

One row per (dataset, duplicate_policy, model, feature) = **1,260 rows**.

If every attribution in a cell is zero the normalisation is undefined and
reported as NaN rather than silently divided.

## 8. Cross-model and cross-dataset comparability

**Valid:** within-cell mean |SHAP|; within-cell normalised importance;
within-cell rank; signed direction; rank concordance between cells.

**Not valid:** pooled raw SHAP magnitude across models; pooled raw magnitude
across datasets; any overall feature ranking produced by averaging raw SHAP.

Three reasons: the six models sit on different output scales; the **SVM is
explained through `decision_function`, so its attributions are signed margins**
while the other five are on their predictive-output scales; and target
prevalence ranges from 6.99% to 28.00%.

## 9. Beeswarm policy (B1, closed)

Beeswarms are produced **systematically for all six confirmatory models** —
**12 figures**, `phase10_beeswarm_<model>__<duplicate_policy>.png`, each
faceted across the five datasets. No model is designated illustrative, so no
post-hoc choice is possible.

**Each dataset panel carries its own free x-axis.** A shared axis would assert
the cross-dataset magnitude comparison §8 forbids.

## 10. Reproducibility and versions

| Item | Value |
|---|---|
| Seed | 42 — model fitting, inner tuning, explain sampling, background sampling, PermutationExplainer |
| Python | 3.12.13 |
| scikit-learn | 1.9.0 |
| SHAP | **0.52.0** |
| Phase 7 search-space fingerprint | `00f3574d994d40ea` |
| Feature order | `CANONICAL_FEATURES`, deterministic |

## 11. Design fingerprint

`phase10_design_fingerprint()` hashes: decision number 14, dataset set, policy
set, model set, feature configuration, balancing, the full explainer mapping,
positive-class index, explain partition, sample rule and maximum, background
rule and size, beeswarm policy, seed 42, the Phase 7 fingerprint, and the SHAP
version. Deterministic, and it moves if any of those move — the run manifest
stores it, so a resumed run under an edited design fails loudly.

## 12. Model-selection firewall

> "Phase 10 explainability outputs are descriptive and must not be used as a
> criterion for Phase 11 model selection. Phase 11 selection criteria remain
> independently frozen. SHAP results must not be used to select a model, change
> hyperparameters, change the feature configuration, introduce balancing, change
> duplicate-policy definitions, or amend the Phase 11 selection rule."

> "The protocol and tests enforce this boundary where technically possible —
> Phase 10 emits no average precision, no performance metric and no model
> quality ranking, and tests assert this. The boundary is nevertheless a
> methodological prohibition on how results are used, not a guarantee that a
> reader cannot be influenced by them."

`assert_no_performance_fields` rejects any Phase 10 output schema containing a
field name matching a performance metric, and a test asserts that no Phase 10
module calls a metric function at all.

## 13. Sealed-test firewall

All nine requirements hold:

1–3. No Phase 10 module references the test feature matrix, the test label
vector, or the sealed-test evaluation helper — asserted by a word-boundary test
over all three Phase 10 modules.
4. Every explained row index satisfies `0 ≤ row_index < n_train`, asserted by
`assert_training_rows` on both the explained and background samples.
5. Explanation data derives only from `split.X_train`.
6–7. No test prediction and no test performance metric is produced.
8. No test observation appears in any SHAP artefact.
9. Provenance records `test_evaluated = False`.

`DatasetSplit` materialises the test partition for accounting and the Phase 3
contamination report. That is materialisation, not model input, and it does not
weaken any requirement above.

## 14. Expected outputs

| Artefact | Rows / count |
|---|---:|
| `reports/tables/phase10_feature_importance.csv` | **1,260** |
| `reports/tables/phase10_model_summary.csv` | **60** |
| `reports/tables/phase10_rank_agreement.csv` | **300** (150 model-pairs + 30 policy-pairs + 120 dataset-pairs) |
| `experiments/results/phase10_manifest.json` | 1 |
| `experiments/explainability/*.npz` | **60** |
| Figures | **15** — importance-by-model, rank heatmap, direction consistency, and 12 beeswarms |

## 15. Preflight

Required before the full run: one cheap cell end to end, and a **measured** SVM
cost across a small partition, a JM1-sized partition, and an actual capped
500-row cell — using the frozen configuration, training data only, writing
nothing.

The SVM cost is **measured, never extrapolated**. Runtime projections on this
project have been wrong by factors of 15, 4 and 4. If the measured cost is high
the run stops and the finding is reported; **D3 is not quietly relaxed.**

## 16. Tests

Policy (counts, derivation, mapping, fingerprint); sampling (determinism,
stratification, size rule, model-independence); explainer mapping (exact,
refusal on unknown models, 3-D reduction, shape validation, non-finite
rejection); data safety (no test identifiers, training-only indices, no
persisted model); firewall (no metric in any schema, no metric function
called); importance arithmetic (mean, normalisation to 1, signed mean, rank,
tie-break, all-zero cell); artefact schema and round-trip; artefact isolation
across five directories; and one no-write integration test running the complete
architecture for one cheap cell.

## 17. Ruling record

| Item | Ruling | Status |
|---|---|---|
| D1 — fitted model | One deployable model per cell | **Approved** |
| D2 — observations | Train-fitted / train-explained, no OOF SHAP | **Approved** |
| D3 — sampling | Stratified min(n_train, 500), background 100, seed 42 | **Approved** |
| D4 — artefacts | Persist raw SHAP as 60 `.npz` | **Approved** |
| B1 — beeswarm scope | All six models, 12 figures | **Approved, closed** |

No methodological item remains open.
