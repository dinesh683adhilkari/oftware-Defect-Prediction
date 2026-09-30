"""Frozen methodology decisions for this study.

This module is the machine-readable form of
``reports/eda/phase3_methodology_freeze.md``. The seven decisions recorded here
were taken by the researcher on the evidence in ``reports/eda/phase3_eda_report.md``
and approved on 2026-09-05, against repository state ``5a66cc7``.

Why the decisions live in code
------------------------------
A methodology recorded only in prose can drift: a later phase quietly changes a
default, and the written protocol and the executed protocol diverge without
anyone noticing. Encoding the decisions here, and asserting them in
``tests/test_policy.py``, means that changing a policy **breaks the build**. A
change then has to be deliberate, visible in a diff, and accompanied by an update
to the freeze document.

Nothing in this module reads or writes ``data/raw``. The raw datasets are frozen
and are never modified.

Scope
-----
These policies define **which population is under study**. They are applied
*before* the train/test split and identically to both partitions. They are not
fold-level transformations and must never be fitted inside cross-validation.
Transformations that *learn parameters* - imputation, scaling, resampling,
feature selection - belong inside the modelling pipeline and are fitted on
training folds only (Decisions 4 and 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sdp.config import INTERIM_DATA_DIR
from sdp.datasets import CANONICAL_FEATURES

# ---------------------------------------------------------------------------
# Freeze metadata
# ---------------------------------------------------------------------------
#: Date the researcher approved the seven decisions below.
METHODOLOGY_FROZEN_ON: str = "2026-09-05"

#: Repository state the decisions were taken against. The commit that *records*
#: the freeze is necessarily a later one; this is the state of the evidence.
METHODOLOGY_FROZEN_AGAINST_COMMIT: str = "5a66cc704db863d4bc79bc591eaaaca1cf31eb57"

#: Human-readable record these constants mirror.
FREEZE_DOCUMENT: str = "reports/eda/phase3_methodology_freeze.md"


@dataclass(frozen=True)
class Decision:
    """One frozen methodological decision."""

    number: int
    title: str
    decision: str
    rationale: str
    forbidden: tuple[str, ...]
    evidence: str


DECISIONS: tuple[Decision, ...] = (
    Decision(
        number=1,
        title="Duplicate policy",
        decision=(
            "Dual-track. The PRIMARY analysis uses the original datasets with no "
            "rows removed. A SENSITIVITY analysis uses a derived copy of each "
            "dataset with exact duplicate rows removed. Both tracks are declared "
            "in advance and both are reported."
        ),
        rationale=(
            "Duplicated rows have roughly half to a third the median loc of their "
            "dataset (KC1 4 vs 9; JM1 7 vs 23), so duplication is concentrated in "
            "small modules and is consistent with the 21-metric suite being unable "
            "to distinguish them, rather than with transcription error. Deleting "
            "them would therefore assert something the evidence does not support. "
            "Keeping them silently would leave KC1 results inflated by an unknown "
            "amount (42.53% exact duplicates). Running both tracks converts the "
            "threat into a measured quantity: the gap between the tracks is the "
            "estimate of duplication bias."
        ),
        forbidden=(
            "removing near-duplicates in either track",
            "removing conflicting-label groups (see Decision 2)",
            "choosing a track after seeing which produces better results",
            "applying de-duplication inside a cross-validation fold",
            "modifying data/raw",
        ),
        evidence="phase3_eda_report.md sections 3 and 5; duplicate_analysis.csv",
    ),
    Decision(
        number=2,
        title="Conflicting labels",
        decision=(
            "Retain all feature-identical observations that carry conflicting "
            "labels, in both tracks. Report them as a threat to validity and "
            "quantify their effect."
        ),
        rationale=(
            "121 conflict groups span the five datasets, covering 22.61% of KC2's "
            "rows and 12.00% of KC1's. Removing them would select observations on "
            "whether they are easy or hard for a classifier, which flatters every "
            "model without improving any. A majority-vote rule is not available "
            "either: 44 of the 121 groups (36%) are tied, so the outcome would be "
            "decided by an arbitrary tie-break. The resulting accuracy ceiling is "
            "a property of the data and is to be reported, not engineered away."
        ),
        forbidden=(
            "deleting conflict groups",
            "majority-vote label resolution",
            "random label selection",
            "manual relabelling",
        ),
        evidence="phase3_eda_report.md section 4; conflict_analysis.csv",
    ),
    Decision(
        number=3,
        title="Status of the D'' (D2) datasets",
        decision=(
            "The five original datasets (CM1, JM1, KC1, KC2, PC1) are the main "
            "study population. CM1_D2, JM1_D2, KC1_D2 and PC1_D2 are "
            "sensitivity/reference datasets only."
        ),
        rationale=(
            "KC2 has no D'' counterpart, so a D''-primary study would cover four "
            "datasets rather than the five required. The cleaning also shifts the "
            "population toward larger modules - KC1's median loc rises 9 -> 20 and "
            "its median Halstead effort 213.97 -> 1600.17 (+648%) - so its higher "
            "defect rate (15.46% -> 25.30%) follows from studying bigger modules, "
            "not from discovering more defects."
        ),
        forbidden=(
            "using a D'' variant as a primary dataset",
            "describing D'' as 'better data' rather than as a different population",
            "comparing a D'' result with a primary result without stating the "
            "population difference",
        ),
        evidence="phase3_eda_report.md section 10; raw_vs_d2_comparison.csv",
    ),
    Decision(
        number=4,
        title="JM1 missing values",
        decision=(
            "Retain the five affected JM1 observations. Missing values are handled "
            "inside the modelling pipeline, with any imputer fitted on the training "
            "portion or fold only. The strategy is documented in the model metadata."
        ),
        rationale=(
            "Five rows (0.046%) each lack the same five columns - uniq_Op, "
            "uniq_Opnd, total_Op, total_Opnd, branchCount - so the missingness is "
            "systematic rather than scattered. Three of the five are defective, but "
            "at n = 5 that ratio carries no statistical weight. Dropping them would "
            "discard three minority-class examples; imputing them in place would "
            "put fitted values into stored data."
        ),
        forbidden=(
            "imputing values into data/raw",
            "imputing on the full dataset before splitting",
            "dropping the rows silently",
        ),
        evidence="phase3_eda_report.md section 6; missing_value_analysis.csv",
    ),
    Decision(
        number=5,
        title="PC1 rows recording loc = 0",
        decision=(
            "Retain all 48 observations. Document them as source-data stub-like "
            "records. Revisit through sensitivity analysis later if they prove "
            "influential."
        ),
        rationale=(
            "All line counts are zero while v(g) and branchCount sit at 1, the "
            "minimum attainable for a connected control-flow graph rather than a "
            "measurement. Only 6 distinct patterns underlie the 48 rows and none is "
            "labelled defective. They read as empty or stub module records, not as "
            "corrupted measurements, and removing them would drop 4.33% of PC1 - "
            "including 48 confirmed non-defective examples from an already severely "
            "imbalanced dataset - on a definitional argument."
        ),
        forbidden=(
            "deleting the rows at this stage",
            "treating them as corrupt without evidence",
        ),
        evidence="phase3_eda_report.md section 9.2; integrity_analysis.csv",
    ),
    Decision(
        number=6,
        title="Skewness, outliers and scaling",
        decision=(
            "No observation is removed for being statistically extreme, and no "
            "dataset-wide transformation is applied. Scaling and transformation, "
            "where a model requires them, are steps inside a model-specific "
            "pipeline, fitted on training data only. Tree-based models receive no "
            "scaling."
        ),
        rationale=(
            "All 105 dataset x feature combinations are right-skewed (1.05-46.21); "
            "a 9-10% outlier rate at the median feature is the 1.5 x IQR fence "
            "behaving as designed on skewed count data, not evidence of corrupt "
            "data. A large, genuinely complex module is a valid extreme "
            "observation. Tree ensembles are invariant to monotone transformations, "
            "so scaling them adds nothing and costs interpretability."
        ),
        forbidden=(
            "removing rows because they exceed a Tukey fence",
            "transforming the stored datasets",
            "fitting a scaler on the full dataset or on the test set",
        ),
        evidence="phase3_eda_report.md section 7; skewness_outliers.csv",
    ),
    Decision(
        number=7,
        title="KC1 / KC2 reporting caveat",
        decision=(
            "Every per-dataset result for KC1 and KC2 is reported alongside its "
            "duplicate rate and conflict-row share, and the influence of that "
            "structure is quantified through the sensitivity track rather than "
            "merely noted."
        ),
        rationale=(
            "KC1 carries 42.53% exact duplicates and 12.00% conflicting rows; KC2 "
            "carries 28.16% and 22.61%. A strong result on either dataset is "
            "uninterpretable without that context, and the imbalance in duplicate "
            "rates across datasets contaminates the cross-dataset comparison in "
            "RQ2, not only the individual scores."
        ),
        forbidden=(
            "reporting a KC1 or KC2 result without its duplicate context",
            "presenting the duplication as a generic limitation without numbers",
        ),
        evidence="phase3_eda_report.md sections 3, 4 and 11",
    ),
    Decision(
        number=8,
        title="Decision-threshold policy",
        decision=(
            "The decision threshold is a FITTED PARAMETER of the classifier, not "
            "a reporting convention. It is selected inside nested cross-validation: "
            "an inner 5-fold split of each outer training fold supplies the scores "
            "the threshold is chosen from, and the outer validation fold is then "
            "scored with it. The primary criterion is MCC maximisation; F1-max and "
            "review-budget operating points at the top 10 percent and top 20 "
            "percent of modules are also reported. Accuracy is never used to choose "
            "a threshold. Thresholds govern practical operating-point metrics ONLY "
            "- model selection remains based on threshold-free average precision. "
            "The final numeric threshold for the selected model is fitted in Phase "
            "11 on the full training portion, immediately before the single test "
            "evaluation."
        ),
        rationale=(
            "Phase 4 reported F1, recall and MCC at the default 0.5 cutoff, which "
            "is arbitrary against a 6.94-20.50 percent positive class and produced "
            "a best non-trivial recall of 0.327. More decisively, the policy is a "
            "prerequisite for Phase 6: resampling shifts the score distribution, so "
            "comparing balancing strategies at a fixed 0.5 cutoff would measure how "
            "far resampling pushed scores across 0.5 rather than whether it "
            "improved the model. Nesting is required because selecting a threshold "
            "on the same out-of-fold scores used to report threshold-dependent "
            "metrics is selection on the evaluation set."
        ),
        forbidden=(
            "selecting a threshold on outer validation folds",
            "selecting a threshold on the sealed test set",
            "optimising a threshold for accuracy",
            "using threshold-dependent metrics to choose between models",
            "freezing the final numeric threshold before Phase 11",
        ),
        evidence="phase4_modelling_report.md sections 4.4, 4.5 and 7.1",
    ),
    Decision(
        number=9,
        title="Statistical comparison protocol",
        decision=(
            "The primary model comparison is a PAIRED BOOTSTRAP over out-of-fold "
            "predictions, with the module as the unit of analysis within each "
            "dataset x duplicate-policy track, 2000 resamples and 95 percent "
            "intervals. A CLUSTER bootstrap resampling feature-identical groups is "
            "reported alongside the naive instance bootstrap, because duplicate "
            "rows make instances non-independent. Four pairwise comparisons are "
            "pre-declared - random_forest against majority, logistic_regression, "
            "hist_gradient_boosting and xgboost - and Holm-corrected. Effect sizes "
            "(delta AP, delta AP lift, Cliff delta) are reported with intervals. "
            "Friedman/Nemenyi across the five datasets may be reported as a "
            "SECONDARY analysis, carrying an explicit statement of its power."
        ),
        rationale=(
            "Cross-validation folds share training data, so a naive paired t-test "
            "over folds understates variance and inflates Type I error. With five "
            "datasets, an exact paired Wilcoxon signed-rank test has a minimum "
            "two-sided p-value of 2/2^5 = 0.0625, so NO pairwise comparison across "
            "datasets can reach p < 0.05 whatever the data; and the Nemenyi "
            "critical difference for k=9, N=5 is about 5.37 on a 1-9 rank scale, "
            "which can separate only the extremes. The module is the real sampling "
            "unit, and bootstrapping it yields intervals rather than unattainable "
            "p-values. Pre-declaring the comparison set is what makes the "
            "multiplicity correction meaningful."
        ),
        forbidden=(
            "naive paired t-tests over cross-validation folds",
            "confirmatory significance claims from five-dataset Wilcoxon tests",
            "reporting p < 0.05 from any n=5 paired test",
            "adding comparisons to the pre-declared set after seeing results",
            "choosing a practical-significance threshold from observed results",
        ),
        evidence="phase5 plan sections 4.1-4.4; phase4_modelling_report.md section 7.3",
    ),
    Decision(
        number=10,
        title="Class-imbalance handling",
        decision=(
            "Phase 6 evaluates exactly four balancing strategies: none, "
            "class_weight, random_oversample and SMOTE. Undersampling is "
            "explicitly excluded. Balancing occurs strictly inside each training "
            "fold, through imblearn.pipeline.Pipeline, in BOTH the inner "
            "(threshold-selection) and the outer (evaluation) loop. Validation "
            "folds, outer out-of-fold observations and the sealed test set are "
            "never balanced, reweighted or otherwise modified. The feature set "
            "remains frozen at all 21 metrics. The grid is 5 datasets x 2 "
            "duplicate policies x 9 models x 4 balancing strategies = 360 cells, "
            "of which 340 are fitted and 20 are recorded as not_applicable "
            "(class_weight is undefined for k-NN and the majority baseline and is "
            "NEVER silently substituted with none). Each cell is reported at all "
            "five frozen threshold policies, giving 1800 result rows (1700 fitted, "
            "100 not_applicable). Nested threshold selection follows the Phase 5 "
            "protocol unchanged and is re-selected independently within every "
            "balancing cell; a threshold is never reused across strategies. The "
            "primary model-selection metric remains average precision. The seed "
            "remains 42. No Phase 6 result evaluates the sealed test set."
        ),
        rationale=(
            "RQ3 is the only research question not yet answered by evidence, and "
            "it could not be answered before Phase 5: resampling shifts the score "
            "distribution, so comparing strategies at a fixed 0.5 cutoff would "
            "measure how far resampling pushed scores across 0.5 rather than "
            "whether the model improved. Decision 8 removes that confound. "
            "Undersampling is excluded on measured grounds: CM1's training portion "
            "holds 38 positives, so balancing by removal would leave about 76 "
            "training rows and variance would swamp any signal. SMOTE is retained "
            "despite a known risk - it interpolates between count-valued metrics "
            "that satisfy deterministic identities such as n = total_Op + "
            "total_Opnd, so it can generate observations that are not merely "
            "unobserved but arithmetically impossible - because excluding the most "
            "widely used method in this literature would be a larger gap than "
            "including it with its infeasibility rate measured and reported."
        ),
        forbidden=(
            "balancing before the train/test split",
            "balancing, reweighting or modifying validation, out-of-fold or test "
            "observations",
            "fitting a sampler using validation or test rows",
            "reusing a threshold across balancing strategies",
            "substituting none for an inapplicable strategy",
            "clipping, rounding, repairing or discarding infeasible synthetic "
            "observations",
            "adding a balancing strategy or a primary comparison after seeing "
            "results",
            "treating the five threshold policies as independent confirmatory "
            "hypotheses",
            "applying BH-FDR or any multiplicity correction other than per-family "
            "Holm to the primary balancing comparisons",
            "hyperparameter tuning, feature selection, feature engineering, "
            "cross-project validation, SHAP, or final test evaluation",
        ),
        evidence=(
            "phase4_modelling_report.md sections 4.5 and 7.2; "
            "phase5_threshold_and_statistics_report.md sections 2, 5 and 6; "
            "phase3_eda_report.md section 9.1"
        ),
    ),
    Decision(
        number=11,
        title="Hyperparameter tuning",
        decision=(
            "Phase 7 tunes exactly seven model x balancing candidates - six "
            "confirmatory (random_forest, hist_gradient_boosting, "
            "logistic_regression, gradient_boosting, xgboost and svm, each with "
            "balancing=none) and one EXPLORATORY (hist_gradient_boosting with "
            "SMOTE) - across the five datasets and both duplicate policies, "
            "giving 70 cells. Each estimator has a bounded, pre-declared search "
            "space enumerated in sdp.tuning.SEARCH_SPACES; the candidate list is "
            "generated deterministically from seed 42 and is frozen before the "
            "grid runs. Selection is by mean inner-fold average precision, ties "
            "broken by candidate order. Tuning is nested: within each outer "
            "training fold an inner 5-fold search selects a configuration, that "
            "configuration's inner out-of-fold scores then select the five frozen "
            "thresholds, and the configuration is refitted on the whole outer "
            "training fold and scored ONCE on the untouched outer validation "
            "fold. Hyperparameters are selected per outer fold and are NEVER "
            "collapsed into one global choice; their stability across folds is "
            "measured and reported instead. The primary estimand is paired "
            "delta AP = AP(tuned) - AP(untuned) on identical out-of-fold "
            "observations. The confirmatory family is dataset x duplicate_policy "
            "(10 families, m = 6); the exploratory candidate is reported outside "
            "that family and is never counted in it. The feature set remains "
            "frozen at all 21 metrics, the seed remains 42, Phase 5 and Phase 6 "
            "out-of-fold artefacts are never overwritten - Phase 7 writes to a "
            "separate directory - and no Phase 7 result evaluates the sealed "
            "test set."
        ),
        rationale=(
            "Phases 4-6 compared models and balancing strategies at library "
            "defaults, so every conclusion so far is a statement about default "
            "configurations. RQ4 asks whether that understates what these models "
            "can do. Tuning must be nested because selecting a configuration on "
            "the same fold used to report its score is the most common source of "
            "optimistic bias in this literature; the outer fold therefore "
            "estimates the performance of the TUNING PROCEDURE, which is the "
            "quantity a practitioner would actually obtain. Per-fold selection "
            "follows from that: collapsing to one global configuration would "
            "require choosing it on data that also produces the reported score. "
            "The search objective is average precision because it is "
            "threshold-free - optimising a thresholded metric would make the "
            "hyperparameter choice depend on the cutoff, which Decision 8 "
            "separates deliberately. The candidate set is restricted rather than "
            "exhaustive because Phase 6 supplies the evidence for it: none is "
            "the default balancing strategy, class_weight and random_oversample "
            "were beaten significantly and never won, and the only positive "
            "descriptive signal (hist_gradient_boosting with SMOTE) had no "
            "Holm-significant advantage and an 86.72% synthetic integrality "
            "violation rate, which is why it is carried as exploratory rather "
            "than confirmatory."
        ),
        forbidden=(
            "selecting hyperparameters using outer validation performance",
            "including outer validation rows in any inner search fold",
            "tuning the decision threshold as a hyperparameter",
            "optimising the search on a threshold-dependent metric",
            "averaging thresholds across outer folds",
            "collapsing per-fold hyperparameters into one global choice and "
            "reporting the outer folds as if they had validated it",
            "adding a model, balancing strategy or search-space value after "
            "seeing results",
            "promoting the exploratory candidate into the confirmatory family",
            "applying BH-FDR or any correction other than per-family Holm to the "
            "primary tuned-vs-untuned comparisons",
            "introducing a practical-significance cutoff",
            "overwriting any Phase 5 or Phase 6 out-of-fold artefact",
            "feature selection, feature engineering, cross-project validation, "
            "SHAP, or final test evaluation",
        ),
        evidence=(
            "phase6_balancing_analysis.md sections 4, 5, 7, 9 and 11; "
            "phase5_threshold_and_statistics_report.md sections 2 and 5"
        ),
    ),
    Decision(
        number=12,
        title="Feature selection",
        decision=(
            "Phase 8 evaluates exactly three feature configurations - "
            "all_21_features (no selector), mi_top_15 and mi_top_10 - against "
            "the six Phase 7 CONFIRMATORY models (random_forest, "
            "hist_gradient_boosting, logistic_regression, gradient_boosting, "
            "xgboost, svm), all with balancing=none, across five datasets and "
            "both duplicate policies: 5 x 2 x 6 x 3 = 180 cells. The selector "
            "is a single pre-declared model-independent filter, "
            "SelectKBest(mutual_info_classif) with discrete_features=False, "
            "n_neighbors=3 and random_state=42, placed INSIDE the pipeline "
            "immediately after median imputation and BEFORE robust scaling, so "
            "it is fitted on training rows only and every model sees the same "
            "mutual-information scores on the same data. The feature "
            "configuration is a FIXED EXPERIMENTAL ARM, not a tuned choice: "
            "within each arm the Phase 7 hyperparameter search is re-run "
            "independently per outer fold, so a configuration is never assumed "
            "to remain optimal after feature reduction. Per-fold "
            "hyperparameters and per-fold feature sets are never collapsed "
            "into a global choice. The primary estimand is paired "
            "delta AP = AP(mi_top_k) - AP(all_21_features) on identical "
            "out-of-fold observations. The confirmatory family is "
            "dataset x duplicate_policy - 10 families of 12 (6 models x 2 "
            "contrasts) - corrected by Holm within family, m = 12, giving 120 "
            "confirmatory contrasts. The seed remains 42, the 21 canonical "
            "features remain the only feature source, Phase 4-7 artefacts are "
            "never modified, and no Phase 8 result evaluates the sealed test "
            "set."
        ),
        rationale=(
            "RQ6 asks whether feature selection improves performance or "
            "reduces complexity. A filter is used rather than a wrapper or an "
            "embedded importance because a wrapper would select features using "
            "the estimator whose performance is then reported, and an embedded "
            "importance would make the selection model-dependent - neither can "
            "answer the question for six models at once. Mutual information is "
            "chosen over a linear criterion because Phase 3 found the metric "
            "distributions heavily skewed and several relationships "
            "non-monotone, which a correlation filter cannot see. K = 15 and "
            "K = 10 bracket a moderate and an aggressive reduction; K = 5 was "
            "considered and NOT admitted - see the forbidden list. The "
            "selector precedes scaling so that tree models and scaled models "
            "receive identical feature sets in every fold; sklearn's mutual "
            "information estimator internally scales each continuous feature, "
            "so this placement changes the scores only by the estimator's own "
            "noise term (measured max difference 1.35e-04 on JM1, with "
            "identical top-15 and top-10 sets). Hyperparameters are re-tuned "
            "inside every arm because Phase 7 selected them over 21 features, "
            "and carrying those choices into a 10-feature model would confound "
            "the feature effect with a stale-configuration effect."
        ),
        forbidden=(
            "fitting the selector on the full dataset, the full training set "
            "before cross-validation, outer validation rows, or test rows",
            "selecting features once and then cross-validating",
            "producing a global feature subset or a global hyperparameter "
            "configuration",
            "carrying Phase 7 hyperparameters into a reduced feature set "
            "without re-tuning",
            "adding a selector, a K value or a model after seeing results",
            "treating selection frequency as causal or as feature importance",
            "applying BH-FDR or any correction other than per-family Holm",
            "introducing a practical-significance cutoff",
            "overwriting any Phase 4-7 artefact",
            "feature engineering, cross-project validation, SHAP, final model "
            "selection, or test evaluation",
        ),
        evidence=(
            "phase7_methodology_freeze.md sections 3 and 5; "
            "phase6_balancing_analysis.md sections 5 and 11; "
            "phase3_eda_report.md sections 6 and 7"
        ),
    ),
    Decision(
        number=13,
        title="Cross-project evaluation",
        decision=(
            "Phase 9 evaluates cross-project transfer over all 20 ordered "
            "source-target pairs (A -> B, A != B) across the five primary "
            "datasets, for the six confirmatory models with balancing=none and "
            "the all_21_features configuration, under both duplicate policies: "
            "240 transfer evaluations from 60 distinct source models. Source "
            "and target must share a duplicate policy, enforced by "
            "assert_policies_match. For each source, model and policy a "
            "configuration is selected by 5-fold inner cross-validation over "
            "the SOURCE TRAINING PARTITION ALONE using the frozen Phase 7 "
            "search spaces and the earliest-candidate tie-break, then refitted "
            "on the whole source training partition. The fitted pipeline, "
            "including imputer and scaler, is applied UNCHANGED to the "
            "TARGET'S TRAINING PARTITION; no target label, feature statistic, "
            "score or threshold enters any selection, and no preprocessing is "
            "refitted on the target. The primary estimand is paired "
            "delta AP = AP(A->B) - AP(within-B) on identical target "
            "observations, against the Phase 7 within-project out-of-fold "
            "artefacts. Inference uses the frozen paired cluster bootstrap "
            "(2000 resamples, 95 per cent, seed 42) with target-side clusters, "
            "module bootstrap secondary, and Holm within TARGET x "
            "duplicate_policy - 10 families, m = 24. Phase 9 writes only to "
            "experiments/oof_cross_project/ and reads NO sealed test "
            "partition; Phase 11 retains its single permitted test evaluation."
        ),
        rationale=(
            "RQ5 is the only research question with no evidence, and the last "
            "one answerable without breaking the seal, which is why it "
            "precedes explainability (Phase 10) and selection (Phase 11). The "
            "full 20-pair matrix is run rather than a subset because the Phase "
            "2 schema harmonisation was performed specifically to make it "
            "legitimate, and selecting pairs afterwards would be post-hoc. "
            "Evaluation uses the target's TRAINING partition for three "
            "reasons: the protocol permits exactly one test evaluation and it "
            "belongs to Phase 11; the within-project out-of-fold artefacts "
            "cover every training row exactly once, so this is the only choice "
            "that permits a paired contrast on identical observations; and the "
            "target test partitions run as small as 75 rows, where power is "
            "already the binding constraint. Preprocessing is deliberately not "
            "refitted on the target: a source-fitted scaler is miscalibrated "
            "on a different project, and that miscalibration is part of the "
            "transfer penalty a practitioner would experience, not a defect to "
            "repair. Repairing it would answer a domain-adaptation question "
            "this study did not ask. Hyperparameters are re-selected inside "
            "the source because Phase 7 chose one configuration per outer "
            "fold, five per cell, and Decision 11 forbids collapsing them."
        ),
        forbidden=(
            "reading any sealed test partition, source-side or target-side",
            "using target labels, feature statistics or scores in source "
            "training, hyperparameter selection or threshold selection",
            "refitting preprocessing on the target, or performing target-side "
            "normalisation, recalibration, domain adaptation or feature "
            "selection",
            "mixing duplicate policies within a transfer pair",
            "self-transfer pairs, or selecting dataset pairs after seeing "
            "results",
            "re-running mutual-information feature selection",
            "including hist_gradient_boosting with SMOTE, or any model outside "
            "the six confirmatory ones",
            "collapsing per-fold or per-source selections into one global "
            "configuration",
            "changing the Holm family or m after seeing results, applying "
            "BH-FDR, or introducing a practical-significance cutoff",
            "selecting a final model, evaluating the sealed test set, "
            "explainability analysis, or feature engineering",
            "overwriting any Phase 4-8 artefact",
            "claiming a fit count or runtime before it has been measured",
        ),
        evidence=(
            "phase9_methodology_freeze.md; phase7_tuning_analysis.md sections "
            "2 and 4; phase8_feature_selection.md sections 17 and 19; "
            "phase3_methodology_freeze.md Decisions 1 and 3"
        ),
    ),
    Decision(
        number=14,
        title="Explainability",
        decision=(
            "Phase 10 explains exactly 60 cells: 5 datasets x 2 duplicate "
            "policies x 6 confirmatory models, with balancing=none and "
            "all_21_features. HGB+SMOTE remains exploratory and is excluded. "
            "For each cell ONE deployable model is fitted - inner 5-fold "
            "cross-validation over the TRAINING PARTITION ONLY using the "
            "frozen Phase 7 search spaces (00f3574d994d40ea), selection by "
            "highest mean inner-fold average precision under the frozen "
            "earliest-candidate tie-break, then a single refit on the "
            "complete training partition - and that one model is explained. "
            "The five Phase 7 outer-fold models, library-default models and "
            "the eventual Phase 11 final model are all excluded. Explanations "
            "are TRAIN-FITTED and TRAIN-EXPLAINED: SHAP values are computed "
            "on observations from the same training partition the model was "
            "fitted on, and no validation, out-of-fold or sealed-test "
            "observation is explained. This is an in-sample description of "
            "what the fitted model uses; it is NOT an unbiased estimate of "
            "generalisation and is not reported as one. The explained sample "
            "is class-stratified min(n_train, 500) at seed 42, and the SAME "
            "row indices serve all six models within a cell; the background "
            "sample is 100 class-stratified training observations at seed 42. "
            "The explainer mapping is frozen and empirically verified: "
            "TreeExplainer for random_forest, hist_gradient_boosting, "
            "gradient_boosting and xgboost; LinearExplainer for "
            "logistic_regression; PermutationExplainer for svm, which both "
            "exact explainers reject. SHAP is applied to the fitted ESTIMATOR "
            "with the pipeline prefix applied to the data beforehand, never "
            "to the pipeline object. Per-class output is reduced by taking "
            "the positive-class slice, and every final matrix is validated as "
            "(n_explained, 21). Global importance per cell is mean |SHAP| per "
            "feature, its within-cell normalisation summing to 1, the signed "
            "mean SHAP, and the within-cell rank - one row per (dataset, "
            "duplicate_policy, model, feature), 1260 rows. Raw SHAP "
            "magnitudes are never pooled or averaged across models or "
            "datasets. Beeswarm visualisations are produced systematically "
            "for ALL SIX confirmatory models under a deterministic filename "
            "convention fixed before any result exists. Raw per-cell SHAP is "
            "persisted as 60 .npz artefacts under experiments/explainability/. "
            "The seed is 42 throughout. No Phase 10 result evaluates the "
            "sealed test set, and Phase 10 emits no performance metric."
        ),
        rationale=(
            "RQ4 asks which software metrics are most influential in "
            "predicting defects - a question about metrics, not about one "
            "model - so all six confirmatory models are explained; answering "
            "from a subset would confound the metric question with an "
            "arbitrary model choice. No fitted model is persisted anywhere in "
            "the project, so Phase 10 must refit. The single deployable model "
            "per cell is chosen because it is the only configuration the "
            "study carries forward, it introduces no new selection stage, and "
            "it reuses the tested Phase 9 fit_source_model architecture "
            "unchanged. The Phase 7 outer-fold models are excluded because "
            "there are five per cell, Decision 11 forbids collapsing them, "
            "and explaining all five would quintuple cost for a stability "
            "measure RQ4 does not ask for. Train-explained observations are "
            "used because SHAP describes the fitted model's internal "
            "behaviour rather than its generalisation; an out-of-fold variant "
            "would require exactly the outer-fold models this decision "
            "excludes. The 500-row cap is uniform across models so that "
            "within-cell comparisons rest on identical observations, and is "
            "necessary because the SVM has no exact explainer and cannot be "
            "explained exhaustively at any reasonable cost. The SVM is "
            "explained through decision_function because the configured SVC "
            "provides no predict_proba, so its attributions are on the margin "
            "scale - a further reason magnitudes are not pooled across models."
        ),
        forbidden=(
            "using Phase 10 explainability output as a criterion for Phase 11 "
            "model selection",
            "using SHAP results to select a model, change hyperparameters, "
            "change the feature configuration, introduce balancing, change "
            "duplicate-policy definitions, or amend the Phase 11 selection "
            "rule",
            "choosing a model because its SHAP results appear more "
            "interpretable or more scientifically plausible",
            "selecting an illustrative beeswarm model after seeing results",
            "reading X_test or y_test, calling evaluate_on_test, or "
            "explaining any non-training observation",
            "fitting a Phase 10 model on, or computing SHAP from, any test "
            "observation",
            "substituting an explainer for a model family without amending "
            "this decision",
            "passing an sklearn pipeline directly to an explainer in place of "
            "the fitted estimator",
            "pooling or averaging raw SHAP magnitudes across models or "
            "datasets, or producing an overall feature ranking from them",
            "introducing feature selection or SMOTE into a confirmatory "
            "explainability cell",
            "explaining the Phase 7 outer-fold models, library-default "
            "models, or a Phase 11 final model",
            "changing the 500-row rule, the background size, or the seed "
            "without explicit approval",
            "reporting in-sample SHAP as evidence of generalisation",
            "emitting any performance metric, average precision, or "
            "model-quality ranking from Phase 10",
        ),
        evidence=(
            "phase10_methodology_freeze.md; phase9_cross_project_analysis.md "
            "section 1; phase8_feature_selection.md section 19; "
            "phase7_tuning_analysis.md sections 2 and 7; research_report.md "
            "section 4 (RQ4) and section 13"
        ),
    ),
    Decision(
        number=15,
        title="Global final model selection and final evaluation",
        decision=(
            "Phase 11 selects ONE GLOBAL MODEL FAMILY across the five "
            "projects and then evaluates it, once per dataset, on the sealed "
            "test partitions. The confirmatory selection universe is exactly "
            "the six models gradient_boosting, hist_gradient_boosting, "
            "logistic_regression, random_forest, svm and xgboost, with "
            "balancing=none, all_21_features and duplicate_policy="
            "primary_all_rows. The HGB+SMOTE exploratory arm, the "
            "MI feature-selection configurations, the D'' datasets and "
            "default-only models are all excluded, and no model family is "
            "added. The selection statistic is the POOLED out-of-fold average "
            "precision: for each family the nested-CV out-of-fold predictions "
            "of all five training partitions are concatenated, every training "
            "observation contributing exactly one prediction, and one average "
            "precision is computed over the 12,103 pooled observations. The "
            "five dataset-specific out-of-fold AP values are reported "
            "DESCRIPTIVELY and are NOT averaged to make the selection. Exact "
            "numerical ties break to the earlier family in the canonical "
            "order listed above; no secondary metric is introduced for "
            "tie-breaking. The sensitivity_exact_dedup track may be reported "
            "descriptively but CANNOT determine the primary selection. "
            "Selection consumes nested cross-validation under the frozen "
            "Phase 7 procedure and search spaces (00f3574d994d40ea): outer "
            "5-fold at random_state 42, inner 5-fold at random_state 43, "
            "highest mean inner-fold AP, earliest-candidate tie-break. ONE "
            "GLOBAL FAMILY does not mean one pooled training table: after the "
            "family is selected it is fitted SEPARATELY to each dataset's "
            "complete training partition, with that dataset's own final "
            "hyperparameters selected by inner 5-fold CV on that training "
            "partition alone, so the five configurations may legitimately "
            "differ. The final decision threshold follows Decision 8 - MCC "
            "maximisation primary, with f1_max, budget_top10 and budget_top20 "
            "reported - and is fitted from TRAINING data only, from the "
            "selected configuration's inner out-of-fold scores over the "
            "complete training partition, immediately before evaluation. "
            "Accuracy is never a threshold criterion and thresholded metrics "
            "never select a model. Only then is the sealed test partition "
            "read: ONE final evaluation event per dataset, five in total, for "
            "the single globally selected family. Test results are terminal - "
            "they never feed back into selection, tuning, thresholding, "
            "preprocessing or the feature set."
        ),
        rationale=(
            "Every earlier phase deliberately deferred selection, so a rule "
            "had to be frozen before any test partition was opened. Pooled "
            "out-of-fold AP is the selection statistic rather than the mean "
            "of five dataset APs because averaging APs computed at different "
            "prevalences weights a 300-row project equally with an 8,708-row "
            "one and mixes quantities on incomparable scales; pooling makes "
            "every training observation count once, which is the same "
            "observation-level footing every paired contrast in Phases 6-9 "
            "used. AP remains the criterion because Decision 8 froze it as "
            "the threshold-free selection metric and because the alternatives "
            "the tie rule excludes - ROC-AUC, MCC, F1, accuracy, threshold "
            "metrics, SHAP importance, Phase 9 transfer, Phase 8 "
            "feature-selection evidence - would each import a different "
            "question into the selection. One family fitted per dataset, "
            "rather than one pooled model, follows from Decisions 1 and 3: "
            "the five projects are different populations with prevalences "
            "from 6.99% to 28.00%, and concatenating them would create a "
            "sixth population this study never characterised. The primary "
            "track is primary_all_rows because Decision 1 made it primary; "
            "allowing the sensitivity track to decide would let a defensible "
            "robustness check silently become the selection."
        ),
        forbidden=(
            "selecting on ROC-AUC, MCC, F1, accuracy, precision, recall, or "
            "any thresholded metric",
            "selecting on Phase 8 feature-selection results, Phase 9 transfer "
            "performance, or Phase 10 SHAP output",
            "selecting on Phase 4 rankings or Phase 7 tuned-versus-default "
            "deltas",
            "averaging the five dataset AP values to choose the global family",
            "letting the sensitivity_exact_dedup track determine the primary "
            "selection",
            "introducing a secondary metric to break a tie",
            "concatenating the five datasets into one training table",
            "forcing one hyperparameter configuration across all five datasets",
            "adding a model family, reintroducing SMOTE or MI feature "
            "selection, or changing the 21-feature set",
            "changing seeds, fold counts, search spaces, preprocessing or "
            "duplicate-policy definitions",
            "reading the sealed test partition before the global family is "
            "selected, the final hyperparameters are chosen and the final "
            "threshold is fitted",
            "using test labels, scores, predictions, prevalence or metrics in "
            "any selection, tuning or threshold decision",
            "evaluating more than one model family on the sealed test set",
            "evaluating a dataset's sealed test partition more than once",
            "retuning, refitting, recalibrating or altering anything after "
            "test results are seen",
        ),
        evidence=(
            "phase11_final_model_selection.md; phase3_methodology_freeze.md "
            "Decisions 1, 3 and 8; phase7_tuning_analysis.md sections 2 and "
            "4; phase9_cross_project_analysis.md section 8"
        ),
    ),
)

DECISIONS_BY_NUMBER: dict[int, Decision] = {d.number: d for d in DECISIONS}


# ---------------------------------------------------------------------------
# Decision 1, operationalised
# ---------------------------------------------------------------------------
#: The primary track: the original population, nothing removed.
DUPLICATE_POLICY_PRIMARY: str = "primary_all_rows"

#: The sensitivity track: exact duplicate rows removed, nothing else.
DUPLICATE_POLICY_SENSITIVITY: str = "sensitivity_exact_dedup"

#: The complete, closed set of duplicate policies. Adding a third policy is a
#: methodological change and must go through the freeze document.
DUPLICATE_POLICIES: tuple[str, ...] = (
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
)

POLICY_DESCRIPTIONS: dict[str, str] = {
    DUPLICATE_POLICY_PRIMARY: (
        "Original dataset, no rows removed. Preserves the source population and "
        "comparability with published defect-prediction studies."
    ),
    DUPLICATE_POLICY_SENSITIVITY: (
        "Exact duplicate rows removed (identical in all 21 features AND the "
        "label). Conflicting-label groups survive as one row per label. "
        "Near-duplicates are NOT removed."
    ),
}

#: Where the derived sensitivity datasets are written. Under data/interim
#: because they are derived, regenerable artefacts - never under data/raw.
DERIVED_DIR: Path = INTERIM_DATA_DIR / "sensitivity_dedup"

_FEATURES: list[str] = list(CANONICAL_FEATURES)


class PolicyError(ValueError):
    """Raised when an unknown or unfrozen policy is requested."""


def validate_policy(policy: str) -> str:
    """Reject any policy that is not one of the two frozen tracks."""
    if policy not in DUPLICATE_POLICIES:
        raise PolicyError(
            f"Unknown duplicate policy {policy!r}. The frozen set is "
            f"{DUPLICATE_POLICIES}. Adding a policy requires updating "
            f"{FREEZE_DOCUMENT} and sdp.policy, not an ad-hoc argument."
        )
    return policy


def apply_duplicate_policy(df: pd.DataFrame, policy: str) -> pd.DataFrame:
    """Return the dataset for one track. The input frame is never modified.

    ``primary_all_rows`` returns an unchanged copy.

    ``sensitivity_exact_dedup`` removes rows identical to an earlier row in
    **both** the 21 features and the label. ``keep="first"`` is used; which
    member of a set of identical rows survives is immaterial precisely because
    they are identical. Conflicting-label groups are preserved (they reduce to
    one row per label, so the group remains a conflict), and near-duplicates are
    untouched - both required by Decisions 1 and 2.
    """
    validate_policy(policy)
    if policy == DUPLICATE_POLICY_PRIMARY:
        return df.copy()
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def removed_row_indices(df: pd.DataFrame, policy: str) -> list[int]:
    """Original row indices the policy would drop. Empty for the primary track."""
    validate_policy(policy)
    if policy == DUPLICATE_POLICY_PRIMARY:
        return []
    return [int(i) for i in df.index[df.duplicated(keep="first")]]


def conflict_group_count(df: pd.DataFrame) -> int:
    """Number of feature-identical groups carrying more than one label."""
    from sdp.config import TARGET_COLUMN

    return int(
        (df.groupby(_FEATURES, dropna=False)[TARGET_COLUMN].nunique() > 1).sum()
    )


def assert_policy_invariants(before: pd.DataFrame, after: pd.DataFrame,
                             policy: str) -> None:
    """Check that a track's output honours the frozen decisions.

    Enforced here rather than only in tests, so that a violation is caught at the
    moment data is produced:

    * **Decision 2** - the number of conflicting-label groups is unchanged.
      De-duplication reduces a conflict group to one row per label, so the group
      still carries two labels and still counts.
    * **Decision 1** - the sensitivity track removes exactly the exact
      duplicates, no more. Any further loss would mean near-duplicates or
      conflicts had been removed.
    * The feature schema is unchanged: no policy drops or adds a column.
    """
    validate_policy(policy)

    if list(before.columns) != list(after.columns):
        raise PolicyError("a duplicate policy must not change the schema")

    before_conflicts = conflict_group_count(before)
    after_conflicts = conflict_group_count(after)
    if before_conflicts != after_conflicts:
        raise PolicyError(
            f"Decision 2 violated: conflicting-label groups changed from "
            f"{before_conflicts} to {after_conflicts} under policy {policy!r}."
        )

    if policy == DUPLICATE_POLICY_PRIMARY:
        if len(after) != len(before):
            raise PolicyError(
                f"Decision 1 violated: the primary track removed "
                f"{len(before) - len(after)} rows; it must remove none."
            )
        return

    expected_removed = int(before.duplicated(keep="first").sum())
    actually_removed = len(before) - len(after)
    if actually_removed != expected_removed:
        raise PolicyError(
            f"Decision 1 violated: the sensitivity track removed "
            f"{actually_removed} rows, but exactly {expected_removed} exact "
            "duplicates exist. Near-duplicates and conflicts must be retained."
        )


# ---------------------------------------------------------------------------
# Decision 8, operationalised
# ---------------------------------------------------------------------------
#: Threshold-selection criteria. "fixed_0.5" is retained so that Phase 4 rows
#: remain describable in the same schema.
THRESHOLD_FIXED: str = "fixed_0.5"
THRESHOLD_MCC_MAX: str = "mcc_max"
THRESHOLD_F1_MAX: str = "f1_max"
THRESHOLD_BUDGET_10: str = "budget_top10"
THRESHOLD_BUDGET_20: str = "budget_top20"

#: The closed set. Adding a criterion is a methodological change, not a code one.
THRESHOLD_POLICIES: tuple[str, ...] = (
    THRESHOLD_FIXED,
    THRESHOLD_MCC_MAX,
    THRESHOLD_F1_MAX,
    THRESHOLD_BUDGET_10,
    THRESHOLD_BUDGET_20,
)

#: The criterion that governs the primary operating point.
PRIMARY_THRESHOLD_POLICY: str = THRESHOLD_MCC_MAX

#: A criterion that may NEVER be used to choose a threshold (Decision 8).
FORBIDDEN_THRESHOLD_CRITERION: str = "accuracy"


# ---------------------------------------------------------------------------
# Decision 9, operationalised
# ---------------------------------------------------------------------------
#: The four comparisons declared before any statistic was computed.
PRE_DECLARED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("random_forest", "majority"),
    ("random_forest", "logistic_regression"),
    ("random_forest", "hist_gradient_boosting"),
    ("random_forest", "xgboost"),
)

#: Confidence level for every interval reported in Phase 5.
CONFIDENCE_LEVEL: float = 0.95

#: Multiple-comparison correction applied across the pre-declared set.
MULTIPLICITY_CORRECTION: str = "holm"

#: Smallest two-sided p-value an exact paired signed-rank test can return with
#: five paired observations: 2 / 2**5. Recorded so the impossibility of reaching
#: p < 0.05 across five datasets is a checkable constant rather than a footnote.
MIN_ATTAINABLE_P_FIVE_DATASETS: float = 2 / 2 ** 5

#: Deliberately NOT set.
#:
#: The Phase 5 plan proposed freezing a practical-significance threshold of
#: delta AP-lift >= 0.25. The researcher rejected that value as arbitrary and
#: required any such threshold to be grounded in the literature. A search of this
#: repository found no effect-size or practical-performance reference: the
#: research report References section is empty by design, and the only citations
#: recorded anywhere are the two dataset-provenance entries in sdp.datasets. No
#: defensible external value therefore exists, and inventing one - or reading one
#: off the observed results - is forbidden by Decision 9.
#:
#: Phase 5 consequently reports the MAGNITUDE of every difference with a 95
#: percent interval and discusses practical importance in prose, without a binary
#: cutoff. If a grounded value emerges from the literature review, it may be
#: added through the amendment procedure.
PRACTICAL_SIGNIFICANCE_THRESHOLD: float | None = None


def validate_threshold_policy(policy: str) -> str:
    """Reject any threshold criterion outside the frozen set (Decision 8)."""
    if policy == FORBIDDEN_THRESHOLD_CRITERION:
        raise PolicyError(
            "Decision 8 forbids optimising a decision threshold for accuracy."
        )
    if policy not in THRESHOLD_POLICIES:
        raise PolicyError(
            f"Unknown threshold policy {policy!r}. The frozen set is "
            f"{THRESHOLD_POLICIES}."
        )
    return policy


# ---------------------------------------------------------------------------
# Decision 10, operationalised
# ---------------------------------------------------------------------------
BALANCING_NONE: str = "none"
BALANCING_CLASS_WEIGHT: str = "class_weight"
BALANCING_RANDOM_OVERSAMPLE: str = "random_oversample"
BALANCING_SMOTE: str = "smote"

#: The closed set. Undersampling is deliberately absent - see Decision 10.
BALANCING_STRATEGIES: tuple[str, ...] = (
    BALANCING_NONE,
    BALANCING_CLASS_WEIGHT,
    BALANCING_RANDOM_OVERSAMPLE,
    BALANCING_SMOTE,
)

#: The reference every primary comparison is made against.
BALANCING_REFERENCE: str = BALANCING_NONE

#: Excluded by decision, recorded so the exclusion is visible in code.
BALANCING_EXCLUDED: dict[str, str] = {
    "random_undersample": (
        "CM1's training portion holds 38 positives; balancing by removal would "
        "leave about 76 training rows and variance would swamp any signal."
    ),
}

#: Models with no class-weight equivalent. Recorded as not_applicable, never
#: silently substituted with `none`. k-NN accepts neither class_weight nor
#: sample_weight; the majority baseline accepts sample_weight but weighting it
#: would make it predict the MINORITY class, destroying the reference floor it
#: exists to provide.
CLASS_WEIGHT_NOT_APPLICABLE: tuple[str, ...] = ("knn", "majority")

#: The confirmatory multiplicity family for Phase 6 (Decision 10).
BALANCING_FAMILY_KEYS: tuple[str, ...] = ("dataset", "duplicate_policy")

#: BH-FDR was proposed and explicitly NOT approved. Per-family Holm is the sole
#: confirmatory correction for the primary balancing comparisons.
BALANCING_MULTIPLICITY_CORRECTION: str = "holm_within_dataset_x_duplicate_policy"

#: Holm's m within each family is the number of comparisons ACTUALLY PERFORMED
#: (25), not the nominal count (27). Two class_weight contrasts per family are
#: not_applicable; a hypothesis never tested cannot be falsely rejected, and
#: using 27 would inflate every adjusted p-value by 27/25 to account for tests
#: that do not exist. Ruled by the researcher on 2026-09-06.
BALANCING_COMPARISONS_PER_FAMILY_NOMINAL: int = 27
BALANCING_COMPARISONS_PER_FAMILY_PERFORMED: int = 25

#: The three primary confirmatory contrasts, each against the unbalanced
#: reference, holding dataset, duplicate policy and model fixed.
PRE_DECLARED_BALANCING_CONTRASTS: tuple[tuple[str, str], ...] = (
    (BALANCING_CLASS_WEIGHT, BALANCING_NONE),
    (BALANCING_RANDOM_OVERSAMPLE, BALANCING_NONE),
    (BALANCING_SMOTE, BALANCING_NONE),
)


class BalancingError(ValueError):
    """Raised when an unknown or excluded balancing strategy is requested."""


def validate_balancing(strategy: str) -> str:
    """Reject any strategy outside the frozen set (Decision 10)."""
    if strategy in BALANCING_EXCLUDED:
        raise BalancingError(
            f"Decision 10 excludes {strategy!r}: {BALANCING_EXCLUDED[strategy]}"
        )
    if strategy not in BALANCING_STRATEGIES:
        raise BalancingError(
            f"Unknown balancing strategy {strategy!r}. The frozen set is "
            f"{BALANCING_STRATEGIES}."
        )
    return strategy


def class_weight_applicable(model: str) -> bool:
    """Whether the class_weight strategy is defined for a model."""
    return model not in CLASS_WEIGHT_NOT_APPLICABLE


def assert_policies_match(source_policy: str, target_policy: str) -> None:
    """Guard for cross-project experiments (RQ5): one policy per transfer pair.

    Training on a primary-track source and testing on a sensitivity-track target
    would confound the transfer effect with the duplicate-policy effect - the two
    populations differ in size, class balance and module-size distribution. The
    comparison would then measure both at once and separate neither.
    """
    validate_policy(source_policy)
    validate_policy(target_policy)
    if source_policy != target_policy:
        raise PolicyError(
            "cross-project experiments must use one duplicate policy for both "
            f"source and target; got source={source_policy!r}, "
            f"target={target_policy!r}. Mixing tracks confounds the transfer "
            "effect with the duplicate-policy effect."
        )


def derived_path(dataset: str) -> Path:
    """Filesystem location of one derived sensitivity dataset."""
    return DERIVED_DIR / f"{dataset}_dedup.csv"


def policy_summary() -> dict[str, object]:
    """Compact record for embedding in experiment rows and model metadata."""
    return {
        "methodology_frozen_on": METHODOLOGY_FROZEN_ON,
        "methodology_frozen_against_commit": METHODOLOGY_FROZEN_AGAINST_COMMIT,
        "freeze_document": FREEZE_DOCUMENT,
        "duplicate_policies": list(DUPLICATE_POLICIES),
        "decisions": {d.number: d.title for d in DECISIONS},
    }


# ---------------------------------------------------------------------------
# Decision 11, operationalised
# ---------------------------------------------------------------------------
#: Roles a Phase 7 candidate can hold. CONFIRMATORY candidates were chosen
#: before the grid ran and carry the Holm correction; the EXPLORATORY candidate
#: is reported beside them but is never counted in the confirmatory family,
#: because Phase 6 gave it descriptive support without a Holm-significant
#: advantage, and its synthetic observations violate integrality in 86.72% of
#: cases. Promoting it after seeing Phase 7 results would be exactly the
#: after-the-fact family change Decision 9 forbids.
ROLE_CONFIRMATORY: str = "confirmatory"
ROLE_EXPLORATORY: str = "exploratory"
TUNING_ROLES: tuple[str, ...] = (ROLE_CONFIRMATORY, ROLE_EXPLORATORY)


@dataclass(frozen=True)
class TuningCandidate:
    """One model x balancing combination admitted to Phase 7."""

    model: str
    balancing: str
    role: str
    rationale: str

    @property
    def key(self) -> str:
        return f"{self.model}__{self.balancing}"


#: The closed Phase 7 candidate set. Six confirmatory plus one exploratory.
#: Every member is justified by Phase 6 evidence, not by convenience: `none` is
#: the default balancing strategy because no balanced contrast in 250 beat it,
#: and `knn`, `decision_tree` and `majority` are absent because a tuned
#: baseline is not a baseline and the two remaining models had no positive
#: signal worth the fits.
PHASE7_CANDIDATES: tuple[TuningCandidate, ...] = (
    TuningCandidate(
        "random_forest", BALANCING_NONE, ROLE_CONFIRMATORY,
        "Strongest default ranker on JM1; Phase 6 showed it is harmed by every "
        "balancing strategy (5 of 6 Holm survivors), so it is tuned unbalanced.",
    ),
    TuningCandidate(
        "hist_gradient_boosting", BALANCING_NONE, ROLE_CONFIRMATORY,
        "Best mean delta AP of any model in Phase 6 and the most responsive to "
        "configuration; the unbalanced arm is the confirmatory one.",
    ),
    TuningCandidate(
        "logistic_regression", BALANCING_NONE, ROLE_CONFIRMATORY,
        "Interpretable linear reference; regularisation strength is the one "
        "hyperparameter most likely to matter on 21 collinear metrics.",
    ),
    TuningCandidate(
        "gradient_boosting", BALANCING_NONE, ROLE_CONFIRMATORY,
        "Classic boosting; included so the boosting family is represented by "
        "more than its histogram variants.",
    ),
    TuningCandidate(
        "xgboost", BALANCING_NONE, ROLE_CONFIRMATORY,
        "Most widely tuned estimator in this literature; omitting it would make "
        "the negative result easy to dismiss.",
    ),
    TuningCandidate(
        "svm", BALANCING_NONE, ROLE_CONFIRMATORY,
        "The only decision_function model in the set, and the one whose "
        "defaults (C=1, gamma='scale') are least likely to suit these features.",
    ),
    TuningCandidate(
        "hist_gradient_boosting", BALANCING_SMOTE, ROLE_EXPLORATORY,
        "Phase 6's only positive model x strategy signal (mean delta AP "
        "+0.0107, 7 of 10 cells positive) - but Holm-significant nowhere, and "
        "the post-hoc best of 25 combinations. Carried to be tested, not "
        "believed.",
    ),
)

#: The confirmatory multiplicity family for Phase 7, matching Decision 10's
#: shape so the two phases are read the same way.
TUNING_FAMILY_KEYS: tuple[str, ...] = ("dataset", "duplicate_policy")
TUNING_MULTIPLICITY_CORRECTION: str = "holm_within_dataset_x_duplicate_policy"

#: m for Holm within each family: the six confirmatory candidates. The
#: exploratory candidate is excluded by design, so m is 6 and not 7.
TUNING_COMPARISONS_PER_FAMILY: int = 6

#: The single pre-declared contrast shape: a tuned candidate against the same
#: model and balancing strategy at library defaults, on identical out-of-fold
#: observations.
PRE_DECLARED_TUNING_CONTRAST: str = "tuned_vs_default"


class TuningError(ValueError):
    """Raised when a candidate outside the frozen Phase 7 set is requested."""


def confirmatory_candidates() -> tuple[TuningCandidate, ...]:
    """The six candidates that carry the Holm correction."""
    return tuple(c for c in PHASE7_CANDIDATES if c.role == ROLE_CONFIRMATORY)


def exploratory_candidates() -> tuple[TuningCandidate, ...]:
    return tuple(c for c in PHASE7_CANDIDATES if c.role == ROLE_EXPLORATORY)


def validate_candidate(model: str, balancing: str) -> TuningCandidate:
    """Reject any model x balancing pair outside the frozen Phase 7 set."""
    for candidate in PHASE7_CANDIDATES:
        if candidate.model == model and candidate.balancing == balancing:
            return candidate
    raise TuningError(
        f"{model!r} with balancing {balancing!r} is not a Phase 7 candidate. "
        f"The frozen set is {[c.key for c in PHASE7_CANDIDATES]}. Adding one "
        f"requires updating {FREEZE_DOCUMENT} and sdp.policy, not an argument."
    )


def candidate_role(model: str, balancing: str) -> str:
    return validate_candidate(model, balancing).role


# ---------------------------------------------------------------------------
# Decision 12, operationalised
# ---------------------------------------------------------------------------
#: The three frozen feature configurations. `all_21_features` inserts NO
#: selector at all rather than a pass-through SelectKBest(k=21): that keeps the
#: baseline arm bit-identical to the Phase 7 confirmatory pipeline, which is
#: what makes the paired contrast a clean test of feature reduction and nothing
#: else. The name matches `sdp.experiment.FEATURE_CONFIG_ALL` so the results
#: schema needs no new vocabulary.
FEATURE_CONFIG_ALL_21: str = "all_21_features"
FEATURE_CONFIG_MI_15: str = "mi_top_15"
FEATURE_CONFIG_MI_10: str = "mi_top_10"

FEATURE_CONFIGS: tuple[str, ...] = (
    FEATURE_CONFIG_ALL_21,
    FEATURE_CONFIG_MI_15,
    FEATURE_CONFIG_MI_10,
)

#: How many features each configuration keeps. None means "all of them".
FEATURE_CONFIG_K: dict[str, int | None] = {
    FEATURE_CONFIG_ALL_21: None,
    FEATURE_CONFIG_MI_15: 15,
    FEATURE_CONFIG_MI_10: 10,
}

#: The single frozen selector, named so the results table records WHAT was done
#: rather than only that something was.
FEATURE_SELECTOR: str = "SelectKBest(mutual_info_classif)"

#: Parameters frozen with it. `discrete_features=False` is passed explicitly
#: rather than left at "auto": auto resolves to False for dense input anyway,
#: but writing it down records the decision that all 21 metrics are treated as
#: continuous. Several are genuinely counts, but they are high-cardinality
#: counts, and a discrete treatment would need binning choices this study has
#: no basis to freeze. `random_state` matters because the continuous estimator
#: adds a small noise term to break ties; without it the selection is not
#: reproducible.
FEATURE_SELECTOR_PARAMS: dict[str, object] = {
    "score_func": "mutual_info_classif",
    "discrete_features": False,
    "n_neighbors": 3,
    "random_state": 42,
}

#: Where the selector sits in the pipeline. After imputation because mutual
#: information cannot accept NaN; before scaling so that tree models and scaled
#: models receive identical feature sets in every fold.
FEATURE_SELECTOR_POSITION: str = "after_impute_before_scale"

#: The six Phase 7 confirmatory models, in Phase 7's own order. Derived from
#: PHASE7_CANDIDATES rather than retyped, so the two can never drift apart.
PHASE8_MODELS: tuple[str, ...] = tuple(
    c.model for c in PHASE7_CANDIDATES if c.role == ROLE_CONFIRMATORY
)

#: Phase 8 runs unbalanced throughout. Phase 6 gave zero Holm-significant
#: results favouring any balancing strategy and six favouring `none`.
PHASE8_BALANCING: str = BALANCING_NONE

#: The confirmatory family for Phase 8, matching Decisions 10 and 11 in shape.
FEATURE_FAMILY_KEYS: tuple[str, ...] = ("dataset", "duplicate_policy")
FEATURE_MULTIPLICITY_CORRECTION: str = "holm_within_dataset_x_duplicate_policy"

#: m for Holm within each family: 6 models x 2 contrasts (mi_top_15 and
#: mi_top_10, each against all_21_features).
FEATURE_COMPARISONS_PER_FAMILY: int = 12

#: The two pre-declared contrasts, each against the all-features baseline.
PRE_DECLARED_FEATURE_CONTRASTS: tuple[tuple[str, str], ...] = (
    (FEATURE_CONFIG_MI_15, FEATURE_CONFIG_ALL_21),
    (FEATURE_CONFIG_MI_10, FEATURE_CONFIG_ALL_21),
)

#: K = 5 was considered during the Phase 8 design and deliberately NOT
#: admitted. Phase 3 showed the Halstead quantities (v, l, d, i, e, b, t) are
#: deterministic functions of the base counts, so the effective dimensionality
#: is well below 21 and an aggressive K is defensible in principle. It is
#: excluded because a univariate filter cannot exploit that - mutual
#: information ranks each feature against the label independently and is blind
#: to the redundancy between them - and because each additional arm costs
#: roughly 15 hours of compute. Recorded here so that adding it later is
#: visibly a methodology change and not a quiet extension.
FEATURE_CONFIGS_CONSIDERED_AND_EXCLUDED: dict[str, str] = {
    "mi_top_5": (
        "Collinearity among the Halstead metrics would justify it, but a "
        "univariate filter cannot act on redundancy, and the arm costs ~15 h. "
        "Excluded before the grid ran; admitting it afterwards would be a "
        "post-hoc family change."
    ),
}


class FeatureConfigError(ValueError):
    """Raised when a feature configuration outside the frozen set is used."""


def validate_feature_config(config: str) -> str:
    """Reject any configuration that is not one of the three frozen arms."""
    if config not in FEATURE_CONFIGS:
        raise FeatureConfigError(
            f"Unknown feature configuration {config!r}. The frozen set is "
            f"{FEATURE_CONFIGS}. Adding one requires updating "
            f"{FREEZE_DOCUMENT} and sdp.policy, not an ad-hoc argument."
        )
    return config


def feature_config_k(config: str) -> int | None:
    """How many features a configuration keeps; None means all 21."""
    validate_feature_config(config)
    return FEATURE_CONFIG_K[config]


# ---------------------------------------------------------------------------
# Decision 13, operationalised
# ---------------------------------------------------------------------------
#: The five primary datasets, in canonical order. Cross-project transfer is
#: defined over these alone: Decision 3 makes the D'' variants
#: sensitivity/reference only, and KC2 has no D'' counterpart, so a D'' matrix
#: would cover four datasets rather than five.
CROSS_PROJECT_DATASETS: tuple[str, ...] = ("CM1", "JM1", "KC1", "KC2", "PC1")

#: Which partition of each side is used. Ruled on 2026-09-27 (checklist items
#: 5 and 7). The target's TRAINING partition is evaluated, never its test
#: partition: the protocol permits exactly one test evaluation and it belongs
#: to Phase 11, and the within-project out-of-fold artefacts cover every
#: training row exactly once, which is what makes the primary estimand a paired
#: contrast on identical observations.
CROSS_PROJECT_SOURCE_PARTITION: str = "source_train"
CROSS_PROJECT_TARGET_PARTITION: str = "target_train"

#: Preprocessing is fitted on the source and applied unchanged. A source-fitted
#: scaler is miscalibrated on a different project, and that miscalibration is
#: part of the transfer penalty being measured - not a defect to repair.
#: Repairing it would answer a domain-adaptation question this study did not ask.
CROSS_PROJECT_TARGET_ADAPTATION: str = "none"

#: The single pre-declared contrast shape.
PRE_DECLARED_TRANSFER_CONTRAST: str = "transfer_vs_within_target"

#: The confirmatory family for Phase 9, keyed on the TARGET because the
#: estimand is a property of the target: every contrast in a family is measured
#: on the same target rows against the same within-project reference.
TRANSFER_FAMILY_KEYS: tuple[str, ...] = ("target_dataset", "duplicate_policy")
TRANSFER_MULTIPLICITY_CORRECTION: str = "holm_within_target_x_duplicate_policy"

#: m for Holm within each family: 4 source projects x 6 confirmatory models.
#: Strict, and accepted in advance - see the freeze document. It will not be
#: relaxed after seeing results.
TRANSFER_COMPARISONS_PER_FAMILY: int = 24


class TransferError(ValueError):
    """Raised when a cross-project pair violates the frozen Phase 9 design."""


def transfer_pairs(datasets: tuple[str, ...] = CROSS_PROJECT_DATASETS
                   ) -> tuple[tuple[str, str], ...]:
    """The 20 ordered source -> target pairs, excluding self-transfer.

    A -> A is not a transfer; the within-project arm is supplied by the
    existing Phase 7 out-of-fold artefacts and is the reference, not a pair.
    """
    return tuple((source, target)
                 for source in datasets for target in datasets
                 if source != target)


def validate_transfer(source: str, target: str, policy: str,
                      target_policy: str | None = None) -> tuple[str, str]:
    """Reject any transfer outside the frozen Phase 9 design.

    Enforces the three things that make a transfer result interpretable: both
    datasets are primary datasets, the pair is not a self-transfer, and source
    and target share a duplicate policy (Decision 1).
    """
    for name, role in ((source, "source"), (target, "target")):
        if name not in CROSS_PROJECT_DATASETS:
            raise TransferError(
                f"{role} {name!r} is not a primary dataset. The frozen set is "
                f"{CROSS_PROJECT_DATASETS}; Decision 3 excludes the D'' variants."
            )
    if source == target:
        raise TransferError(
            f"{source!r} -> {target!r} is a self-transfer, which Decision 13 "
            "excludes. The within-project arm comes from the Phase 7 "
            "out-of-fold artefacts."
        )
    assert_policies_match(policy, target_policy if target_policy is not None
                          else policy)
    return source, target


def transfer_family(target: str, policy: str) -> str:
    """The Holm family a transfer contrast belongs to: target x policy."""
    validate_policy(policy)
    if target not in CROSS_PROJECT_DATASETS:
        raise TransferError(f"unknown target dataset {target!r}")
    return f"{target}|{policy}"


# ---------------------------------------------------------------------------
# Decision 14, operationalised
# ---------------------------------------------------------------------------
#: Derived, never retyped: Phase 10 explains exactly the confirmatory set that
#: Phases 8 and 9 carried, over the five primary datasets. Deriving these means
#: the three phases cannot drift apart.
PHASE10_DATASETS: tuple[str, ...] = CROSS_PROJECT_DATASETS
PHASE10_MODELS: tuple[str, ...] = PHASE8_MODELS
PHASE10_BALANCING: str = BALANCING_NONE
PHASE10_FEATURE_CONFIG: str = FEATURE_CONFIG_ALL_21

#: Explanations are computed on the TRAINING partition of the same split the
#: model was fitted on. There is no out-of-fold, validation or test variant.
EXPLAIN_PARTITION: str = "train"

#: Explained sample: class-stratified min(n_train, 500) at seed 42. The cap
#: exists because the SVM has no exact explainer; it is uniform across models
#: so that within-cell comparisons rest on identical observations.
EXPLAIN_SAMPLE_MAX: int = 500
EXPLAIN_SAMPLE_RULE: str = "class_stratified_min_n_train_500"

#: Background (reference) sample for the explainers that need one.
EXPLAIN_BACKGROUND_SIZE: int = 100
EXPLAIN_BACKGROUND_RULE: str = "class_stratified_training_only"

#: Frozen and empirically verified against the fitted estimators. The SVM entry
#: is not a preference: TreeExplainer and LinearExplainer both raise
#: InvalidModelError on the configured SVC, so a model-agnostic explainer is
#: the only option. An explainer is never substituted silently.
SHAP_EXPLAINER_MAPPING: dict[str, str] = {
    "random_forest": "TreeExplainer",
    "hist_gradient_boosting": "TreeExplainer",
    "gradient_boosting": "TreeExplainer",
    "xgboost": "TreeExplainer",
    "logistic_regression": "LinearExplainer",
    "svm": "PermutationExplainer",
}

#: Where a per-class SHAP result must be sliced. random_forest verifiably
#: returns (n, 21, 2); the other tree models return (n, 21).
SHAP_POSITIVE_CLASS_INDEX: int = 1

#: B1, closed 2026-09-28: beeswarms are produced for every confirmatory model,
#: so no model can be designated illustrative after results are seen.
BEESWARM_POLICY: str = "all_six_confirmatory_models"

EXPLAINABILITY_CELLS: int = 60
EXPLAINABILITY_IMPORTANCE_ROWS: int = 1260
EXPLAINABILITY_ARTEFACTS: int = 60

#: Verified environment the explainer mapping was established against.
SHAP_VERSION_VERIFIED: str = "0.52.0"

#: Recorded limitation of the frozen background design, accepted rather than
#: designed around: PC1 prevalence is 6.99-7.34%, so a 100-row stratified
#: background holds only 7 positives on both tracks.
EXPLAIN_BACKGROUND_KNOWN_LIMITATION: str = (
    "PC1 yields a minimum of 7 positive observations in the 100-row "
    "class-stratified background sample on both duplicate-policy tracks. "
    "Accepted as a limitation of the frozen background design."
)

#: The model-selection firewall, verbatim, so the prose and the code carry the
#: same words. Deliberately NOT phrased as a structural impossibility: it
#: constrains the protocol, not a reader's judgement.
MODEL_SELECTION_FIREWALL: str = (
    "Phase 10 explainability outputs are descriptive and must not be used as "
    "a criterion for Phase 11 model selection. Phase 11 selection criteria "
    "remain independently frozen. SHAP results must not be used to select a "
    "model, change hyperparameters, change the feature configuration, "
    "introduce balancing, change duplicate-policy definitions, or amend the "
    "Phase 11 selection rule."
)

MODEL_SELECTION_FIREWALL_SCOPE: str = (
    "The protocol and tests enforce this boundary where technically possible "
    "- Phase 10 emits no average precision, no performance metric and no "
    "model quality ranking, and tests assert this. The boundary is "
    "nevertheless a methodological prohibition on how results are used, not a "
    "guarantee that a reader cannot be influenced by them."
)

#: Field-name fragments that must never appear in a Phase 10 output schema.
#: Phase 10 must not become a hidden model-selection channel.
FORBIDDEN_PHASE10_METRIC_FIELDS: tuple[str, ...] = (
    "average_precision", "roc_auc", "f1", "mcc", "precision", "recall",
    "specificity", "accuracy", "balanced_accuracy", "ap_lift",
    "model_quality", "model_rank",
)


class ExplainabilityError(ValueError):
    """Raised when a Phase 10 request violates the frozen Decision 14 design."""


def validate_explainer(model: str) -> str:
    """The frozen explainer for one model, or a refusal.

    Refusing loudly is the point. An unknown model silently falling back to a
    model-agnostic explainer would change the methodology without changing the
    freeze document, and the SVM attributions would then look like the tree
    models without anyone noticing the scale difference.
    """
    if model not in SHAP_EXPLAINER_MAPPING:
        raise ExplainabilityError(
            f"{model!r} has no frozen explainer. Decision 14 covers exactly "
            f"{sorted(SHAP_EXPLAINER_MAPPING)}; adding a model requires "
            f"updating {FREEZE_DOCUMENT} and sdp.policy, not an argument."
        )
    if model not in PHASE10_MODELS:
        raise ExplainabilityError(
            f"{model!r} is not a Phase 10 confirmatory model."
        )
    return SHAP_EXPLAINER_MAPPING[model]


def explain_sample_size(n_train: int) -> int:
    """How many training rows a cell explains: min(n_train, 500)."""
    if n_train <= 0:
        raise ExplainabilityError(f"n_train must be positive, got {n_train}")
    return min(int(n_train), EXPLAIN_SAMPLE_MAX)


def phase10_design_fingerprint() -> str:
    """SHA-256 of everything Decision 14 freezes.

    Stored in the run manifest. A grid resumed after someone changed the
    sample cap, the background size, the explainer mapping or the model set
    would otherwise mix two methodologies in one results table in silence.
    """
    import hashlib
    import json

    payload = {
        "decision": 14,
        "datasets": list(PHASE10_DATASETS),
        "duplicate_policies": list(DUPLICATE_POLICIES),
        "models": list(PHASE10_MODELS),
        "feature_config": PHASE10_FEATURE_CONFIG,
        "balancing": PHASE10_BALANCING,
        "features": list(CANONICAL_FEATURES),
        "explainer_mapping": dict(sorted(SHAP_EXPLAINER_MAPPING.items())),
        "positive_class_index": SHAP_POSITIVE_CLASS_INDEX,
        "explain_partition": EXPLAIN_PARTITION,
        "explain_sample_rule": EXPLAIN_SAMPLE_RULE,
        "explain_sample_max": EXPLAIN_SAMPLE_MAX,
        "background_rule": EXPLAIN_BACKGROUND_RULE,
        "background_size": EXPLAIN_BACKGROUND_SIZE,
        "beeswarm_policy": BEESWARM_POLICY,
        "seed": 42,
        "phase7_search_space_sha256_prefix": "00f3574d994d40ea",
        "shap_version": SHAP_VERSION_VERIFIED,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Decision 15, operationalised
# ---------------------------------------------------------------------------
#: The five projects, derived so Phases 9-11 cannot drift apart.
PHASE11_DATASETS: tuple[str, ...] = CROSS_PROJECT_DATASETS

#: The confirmatory selection universe, in the CANONICAL ORDER that breaks an
#: exact numerical tie. The order is alphabetical, which is arbitrary but
#: stated in advance - that is what makes it a rule rather than a preference.
GLOBAL_SELECTION_ORDER: tuple[str, ...] = (
    "gradient_boosting",
    "hist_gradient_boosting",
    "logistic_regression",
    "random_forest",
    "svm",
    "xgboost",
)

#: The primary track. Decision 1 made primary_all_rows primary; the
#: sensitivity track may be reported but must never decide the selection.
PHASE11_DUPLICATE_POLICY: str = DUPLICATE_POLICY_PRIMARY
PHASE11_SENSITIVITY_POLICY: str = DUPLICATE_POLICY_SENSITIVITY
PHASE11_BALANCING: str = BALANCING_NONE
PHASE11_FEATURE_CONFIG: str = FEATURE_CONFIG_ALL_21

#: The selection statistic. Pooled, not averaged: averaging five APs computed
#: at prevalences from 6.99% to 28.00% would weight a 300-row project equally
#: with an 8,708-row one.
GLOBAL_SELECTION_METRIC: str = "pooled_oof_average_precision"
GLOBAL_SELECTION_UNIT: str = "global_model_family"

#: Total training observations pooled across the five primary-track partitions.
#: Pinned so that a silently changed split is caught rather than absorbed.
GLOBAL_SELECTION_POOLED_ROWS: int = 12103

#: Nested CV, unchanged from Decision 11.
PHASE11_OUTER_SPLITS: int = 5
PHASE11_INNER_SPLITS: int = 5
PHASE11_INNER_RANDOM_STATE: int = 43
PHASE11_HYPERPARAMETER_SELECTION: str = "frozen_phase7_inner_cv"

#: Decision 8, applied at the end: MCC maximisation is primary, the other
#: three are reported operating points. Accuracy is never a criterion.
PHASE11_THRESHOLD_PRIMARY: str = THRESHOLD_MCC_MAX
PHASE11_THRESHOLD_REPORTED: tuple[str, ...] = (
    THRESHOLD_MCC_MAX, THRESHOLD_F1_MAX, THRESHOLD_BUDGET_10,
    THRESHOLD_BUDGET_20,
)

#: One selection event; five evaluation events. Recorded explicitly because
#: earlier documents say "exactly one test evaluation, for the selected
#: model", which was written when a single final model was envisaged. Under
#: Decision 15 the selected FAMILY is fitted per dataset, so the honest
#: reading is one evaluation per dataset for that one family.
PHASE11_TEST_EVALUATION_POLICY: str = "final_only"
PHASE11_SELECTION_EVENTS: int = 1
PHASE11_TEST_EVALUATION_EVENTS: int = 5

#: Evidence a selection may NOT consume. Enumerated so the prohibition is
#: checkable rather than merely stated.
FORBIDDEN_SELECTION_EVIDENCE: tuple[str, ...] = (
    "roc_auc", "mcc", "f1", "accuracy", "precision", "recall", "specificity",
    "threshold", "shap", "transfer", "feature_selection", "test_",
)


class FinalSelectionError(ValueError):
    """Raised when a Phase 11 request violates the frozen Decision 15 design."""


class SealedTestError(RuntimeError):
    """Raised when the sealed test partition is reached out of order."""


def validate_selection_candidate(model: str) -> str:
    """Reject any model outside the frozen confirmatory selection universe."""
    if model not in GLOBAL_SELECTION_ORDER:
        raise FinalSelectionError(
            f"{model!r} is not in the Decision 15 selection universe "
            f"{GLOBAL_SELECTION_ORDER}. Adding a family requires updating "
            f"{FREEZE_DOCUMENT} and sdp.policy, not an argument."
        )
    return model


def break_selection_tie(candidates: list[str]) -> str:
    """The earlier family in canonical order wins an exact tie.

    Stated in advance so that a tie is resolved by a rule rather than by
    whichever row a sort happened to place first.
    """
    if not candidates:
        raise FinalSelectionError("no candidates to break a tie between")
    for model in GLOBAL_SELECTION_ORDER:
        if model in candidates:
            return model
    raise FinalSelectionError(
        f"none of {candidates} is in the selection universe")


def decision15_design_fingerprint() -> str:
    """SHA-256 of everything Decision 15 freezes.

    Distinct from the Phase 10 fingerprint and not reused. Stored in the
    Phase 11 manifest so that a run resumed under an edited selection rule,
    universe or metric fails loudly instead of mixing two protocols.
    """
    import hashlib
    import json

    payload = {
        "decision": 15,
        "phase": 11,
        "datasets": list(PHASE11_DATASETS),
        "models": list(GLOBAL_SELECTION_ORDER),
        "duplicate_policy": PHASE11_DUPLICATE_POLICY,
        "feature_config": PHASE11_FEATURE_CONFIG,
        "balancing": PHASE11_BALANCING,
        "features": list(CANONICAL_FEATURES),
        "selection_metric": GLOBAL_SELECTION_METRIC,
        "selection_unit": GLOBAL_SELECTION_UNIT,
        "pooled_rows": GLOBAL_SELECTION_POOLED_ROWS,
        "hyperparameter_selection": PHASE11_HYPERPARAMETER_SELECTION,
        "outer_cv": PHASE11_OUTER_SPLITS,
        "inner_cv": PHASE11_INNER_SPLITS,
        "inner_random_state": PHASE11_INNER_RANDOM_STATE,
        "threshold_primary": PHASE11_THRESHOLD_PRIMARY,
        "threshold_reported": list(PHASE11_THRESHOLD_REPORTED),
        "test_evaluation": PHASE11_TEST_EVALUATION_POLICY,
        "selection_events": PHASE11_SELECTION_EVENTS,
        "test_evaluation_events": PHASE11_TEST_EVALUATION_EVENTS,
        "tie_rule": "earliest_in_canonical_order",
        "seed": 42,
        "phase7_search_space_sha256_prefix": "00f3574d994d40ea",
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
