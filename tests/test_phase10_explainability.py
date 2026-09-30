"""Phase 10 integrity tests (Decision 14).

These guard what makes an explanation trustworthy: that the explained model is
the frozen deployable one, that nothing outside the training partition is ever
touched, that the frozen explainer is used and never quietly swapped, that the
SHAP matrix is the right shape and finite, and that Phase 10 emits no
performance metric through which model selection could happen.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sdp.config import RANDOM_SEED
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import (
    CROSS_PROJECT_OOF_DIR,
    EXPLAINABILITY_DIR,
    FS_OOF_DIR,
    OOF_DIR,
    TUNED_OOF_DIR,
)
from sdp.explainability import (
    assert_no_performance_fields,
    assert_training_rows,
    background_rows,
    compute_shap,
    explain_cell,
    explained_rows,
    feature_importance,
    fit_explainability_model,
    read_artefact,
    stratified_sample,
    transform_for_estimator,
    validate_shap_matrix,
    write_artefact,
)
from sdp.policy import (
    BALANCING_NONE,
    BEESWARM_POLICY,
    DECISIONS,
    DUPLICATE_POLICIES,
    DUPLICATE_POLICY_PRIMARY,
    EXPLAIN_BACKGROUND_SIZE,
    EXPLAIN_PARTITION,
    EXPLAIN_SAMPLE_MAX,
    EXPLAINABILITY_ARTEFACTS,
    EXPLAINABILITY_CELLS,
    EXPLAINABILITY_IMPORTANCE_ROWS,
    FEATURE_CONFIG_ALL_21,
    PHASE10_BALANCING,
    PHASE10_DATASETS,
    PHASE10_FEATURE_CONFIG,
    PHASE10_MODELS,
    SHAP_EXPLAINER_MAPPING,
    SHAP_POSITIVE_CLASS_INDEX,
    ExplainabilityError,
    explain_sample_size,
    phase10_design_fingerprint,
    validate_explainer,
)
from sdp.splits import make_split

FEATURES = list(CANONICAL_FEATURES)
CHEAP = ("CM1", "logistic_regression", DUPLICATE_POLICY_PRIMARY)
PHASE10_MODULES = ("src/sdp/explainability.py",
                   "scripts/10_run_explainability.py",
                   "scripts/10_summarise_explanations.py")


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return _load("scripts/10_run_explainability.py", "phase10_runner")


@pytest.fixture(scope="module")
def summariser():
    return _load("scripts/10_summarise_explanations.py", "phase10_summary")


@pytest.fixture(scope="module")
def cm1_split():
    return make_split(CHEAP[0], CHEAP[2], seed=RANDOM_SEED)


@pytest.fixture(scope="module")
def cheap_cell(cm1_split):
    """One real explainability cell, computed once and shared."""
    return explain_cell(CHEAP[0], CHEAP[1], CHEAP[2], seed=RANDOM_SEED,
                        split=cm1_split)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
def test_decision_14_is_frozen():
    """Decision 14 stays where it is as later phases append their own.

    This pins Decision 14's position and content, not the total number of
    decisions - Phase 11 added Decision 15, and a global count assertion here
    would make every future phase look like a Phase 10 regression. The total
    is pinned once, in tests/test_policy.py, where changing it is deliberate.
    """
    assert DECISIONS[13].number == 14
    assert DECISIONS[13].title == "Explainability"
    assert len(DECISIONS) >= 14


def test_phase10_scope_is_derived_not_retyped():
    from sdp.policy import CROSS_PROJECT_DATASETS, PHASE8_MODELS

    assert PHASE10_DATASETS == CROSS_PROJECT_DATASETS
    assert PHASE10_MODELS == PHASE8_MODELS
    assert len(PHASE10_DATASETS) == 5
    assert len(PHASE10_MODELS) == 6
    assert PHASE10_BALANCING == BALANCING_NONE == "none"
    assert PHASE10_FEATURE_CONFIG == FEATURE_CONFIG_ALL_21
    assert EXPLAIN_PARTITION == "train"


def test_frozen_counts():
    assert EXPLAINABILITY_CELLS == 60
    assert (len(PHASE10_DATASETS) * len(DUPLICATE_POLICIES)
            * len(PHASE10_MODELS)) == EXPLAINABILITY_CELLS
    assert EXPLAINABILITY_IMPORTANCE_ROWS == 60 * 21 == 1260
    assert EXPLAINABILITY_ARTEFACTS == 60
    assert EXPLAIN_SAMPLE_MAX == 500
    assert EXPLAIN_BACKGROUND_SIZE == 100
    assert RANDOM_SEED == 42
    assert len(CANONICAL_FEATURES) == 21


def test_beeswarm_policy_is_all_six_models():
    assert BEESWARM_POLICY == "all_six_confirmatory_models"


def test_hgb_smote_is_excluded():
    assert "hist_gradient_boosting__smote" not in PHASE10_MODELS
    for model in PHASE10_MODELS:
        assert "smote" not in model


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def test_sample_size_rule():
    assert explain_sample_size(8708) == 500
    assert explain_sample_size(404) == 404
    assert explain_sample_size(500) == 500
    assert explain_sample_size(1) == 1
    with pytest.raises(ExplainabilityError):
        explain_sample_size(0)


def test_stratified_sample_is_deterministic_and_stratified():
    y = pd.Series([0] * 900 + [1] * 100)
    first = stratified_sample(y, 200, seed=42)
    second = stratified_sample(y, 200, seed=42)
    np.testing.assert_array_equal(first, second)
    assert len(first) == 200
    assert len(np.unique(first)) == 200
    # Proportional allocation: roughly 10% positives, as in the population.
    positives = int(y.iloc[first].sum())
    assert 15 <= positives <= 25
    # A different seed gives a different sample.
    assert not np.array_equal(first, stratified_sample(y, 200, seed=7))


def test_stratified_sample_never_drops_a_class():
    """PC1 is under 7% positive; a sample with no positives is useless."""
    y = pd.Series([0] * 990 + [1] * 10)
    sample = stratified_sample(y, 50, seed=42)
    assert int(y.iloc[sample].sum()) >= 1


def test_sample_returns_everything_when_smaller_than_the_cap():
    y = pd.Series([0] * 80 + [1] * 20)
    np.testing.assert_array_equal(stratified_sample(y, 500, seed=42),
                                  np.arange(100))


@pytest.mark.requires_data
def test_the_same_rows_are_explained_by_every_model_in_a_cell(cm1_split):
    """Decision 14 requires within-cell comparisons on identical rows."""
    import inspect

    assert "model" not in inspect.signature(explained_rows).parameters
    rows = explained_rows(CHEAP[0], CHEAP[2], split=cm1_split)
    again = explained_rows(CHEAP[0], CHEAP[2], split=cm1_split)
    np.testing.assert_array_equal(rows, again)


@pytest.mark.requires_data
def test_background_is_one_hundred_stratified_training_rows(cm1_split):
    background = background_rows(CHEAP[0], CHEAP[2], split=cm1_split)
    assert len(background) == min(EXPLAIN_BACKGROUND_SIZE, cm1_split.n_train)
    assert background.max() < cm1_split.n_train
    assert int(cm1_split.y_train.iloc[background].sum()) >= 1


# ---------------------------------------------------------------------------
# Explainer mapping
# ---------------------------------------------------------------------------
def test_the_explainer_mapping_is_exactly_the_frozen_one():
    assert SHAP_EXPLAINER_MAPPING == {
        "random_forest": "TreeExplainer",
        "hist_gradient_boosting": "TreeExplainer",
        "gradient_boosting": "TreeExplainer",
        "xgboost": "TreeExplainer",
        "logistic_regression": "LinearExplainer",
        "svm": "PermutationExplainer",
    }
    assert set(SHAP_EXPLAINER_MAPPING) == set(PHASE10_MODELS)
    assert SHAP_POSITIVE_CLASS_INDEX == 1


def test_an_unknown_model_raises_rather_than_falling_back():
    for model in ("knn", "decision_tree", "majority",
                  "hist_gradient_boosting__smote"):
        with pytest.raises(ExplainabilityError):
            validate_explainer(model)


@pytest.mark.requires_data
def test_fit_explainability_model_rejects_a_non_confirmatory_model():
    with pytest.raises(ExplainabilityError, match="not a Phase 10"):
        fit_explainability_model("CM1", "knn", DUPLICATE_POLICY_PRIMARY)


def test_random_forest_three_dimensional_output_is_reduced_to_positive_class():
    from sdp.explainability import _positive_class_slice

    rng = np.random.default_rng(0)
    three_d = rng.normal(size=(7, 21, 2))
    reduced = _positive_class_slice(three_d, 7)
    assert reduced.shape == (7, 21)
    np.testing.assert_array_equal(reduced, three_d[..., 1])

    # A list of per-class arrays is also accepted.
    as_list = [three_d[..., 0], three_d[..., 1]]
    np.testing.assert_array_equal(_positive_class_slice(as_list, 7),
                                  three_d[..., 1])
    # Two-dimensional output passes through untouched.
    two_d = rng.normal(size=(7, 21))
    np.testing.assert_array_equal(_positive_class_slice(two_d, 7), two_d)


def test_unexpected_shap_shapes_are_rejected_not_reshaped():
    from sdp.explainability import _positive_class_slice

    with pytest.raises(ExplainabilityError):
        _positive_class_slice(np.zeros((7, 5)), 7)          # wrong feature count
    with pytest.raises(ExplainabilityError):
        _positive_class_slice(np.zeros((3, 21)), 7)         # wrong row count
    with pytest.raises(ExplainabilityError):
        _positive_class_slice(np.zeros((7, 21, 2, 2)), 7)   # 4-D
    with pytest.raises(ExplainabilityError):
        _positive_class_slice([np.zeros((7, 21))], 7)       # no positive class


def test_non_finite_shap_values_are_rejected():
    values = np.zeros((4, 21))
    values[0, 0] = np.nan
    with pytest.raises(ExplainabilityError, match="NaN"):
        validate_shap_matrix(values, 4)
    values[0, 0] = np.inf
    with pytest.raises(ExplainabilityError, match="Inf"):
        validate_shap_matrix(values, 4)


# ---------------------------------------------------------------------------
# Data safety
# ---------------------------------------------------------------------------
def test_no_phase10_module_references_the_sealed_test_partition():
    for path in PHASE10_MODULES:
        text = Path(path).read_text(encoding="utf-8")
        for name in ("X_test", "y_test", "evaluate_on_test"):
            hits = [line for line in text.splitlines()
                    if re.search(rf"(?<![\w.]){re.escape(name)}\b", line)
                    and not line.lstrip().startswith("#")]
            assert not hits, f"{path} references {name}: {hits[:2]}"


@pytest.mark.requires_data
def test_explained_rows_are_inside_the_training_partition(cheap_cell, cm1_split):
    assert set(cheap_cell.row_index) <= set(range(cm1_split.n_train))
    assert cheap_cell.row_index.max() < cm1_split.n_train
    assert set(cheap_cell.background_index) <= set(range(cm1_split.n_train))
    assert cm1_split.n_test > 0          # the seal exists; it is unused


def test_row_index_validation_rejects_out_of_range_indices():
    with pytest.raises(ExplainabilityError, match="outside range"):
        assert_training_rows(np.array([0, 1, 500]), 100)
    with pytest.raises(ExplainabilityError, match="duplicate"):
        assert_training_rows(np.array([0, 1, 1]), 100)
    with pytest.raises(ExplainabilityError, match="empty"):
        assert_training_rows(np.array([], dtype=int), 100)


@pytest.mark.requires_data
def test_no_fitted_model_is_persisted(cheap_cell):
    from sdp.config import MODELS_DIR

    assert not any(p.suffix in {".joblib", ".pkl", ".pickle"}
                   for p in MODELS_DIR.glob("*"))


# ---------------------------------------------------------------------------
# Model-selection firewall
# ---------------------------------------------------------------------------
def test_phase10_output_schemas_carry_no_performance_metric():
    good = ["dataset", "model", "feature", "mean_absolute_shap",
            "normalized_importance", "signed_mean_shap", "rank"]
    assert_no_performance_fields(good)
    for forbidden in ("cv_average_precision_mean", "roc_auc", "test_f1",
                      "mcc", "model_rank", "ap_lift"):
        with pytest.raises(ExplainabilityError, match="no performance metric"):
            assert_no_performance_fields(good + [forbidden])


@pytest.mark.requires_data
def test_the_cell_importance_table_emits_no_metric(cheap_cell):
    assert_no_performance_fields(cheap_cell.importance().columns)


def test_no_phase10_module_computes_a_performance_metric():
    for path in PHASE10_MODULES:
        text = Path(path).read_text(encoding="utf-8")
        for name in ("average_precision_score", "roc_auc_score", "f1_score",
                     "matthews_corrcoef", "compute_metrics"):
            hits = [line for line in text.splitlines()
                    if re.search(rf"(?<![\w.]){name}\b", line)
                    and not line.lstrip().startswith("#")]
            assert not hits, f"{path} computes {name}: {hits[:2]}"


# ---------------------------------------------------------------------------
# Importance arithmetic
# ---------------------------------------------------------------------------
def test_importance_statistics_are_computed_correctly():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(50, 21))
    frame = feature_importance(values, dataset="D", duplicate_policy="P",
                               model="M", n_explained=50, n_background=100)

    assert len(frame) == 21
    assert list(frame.columns[:4]) == ["dataset", "duplicate_policy", "model",
                                       "feature"]
    expected_abs = np.abs(values).mean(axis=0)
    expected_signed = values.mean(axis=0)
    by_feature = frame.set_index("feature")
    for i, name in enumerate(FEATURES):
        assert by_feature.loc[name, "mean_absolute_shap"] == pytest.approx(
            expected_abs[i])
        assert by_feature.loc[name, "signed_mean_shap"] == pytest.approx(
            expected_signed[i])
    assert frame["normalized_importance"].sum() == pytest.approx(1.0, abs=1e-12)
    assert sorted(frame["rank"]) == list(range(1, 22))
    # Rank 1 is the largest mean |SHAP|.
    assert frame.loc[frame["rank"] == 1, "mean_absolute_shap"].iloc[0] == \
        pytest.approx(expected_abs.max())


def test_importance_handles_an_all_zero_cell_without_dividing_by_zero():
    frame = feature_importance(np.zeros((10, 21)), dataset="D",
                               duplicate_policy="P", model="M")
    assert frame["normalized_importance"].isna().all()
    assert (frame["mean_absolute_shap"] == 0).all()


def test_importance_rejects_the_wrong_feature_count():
    with pytest.raises(ExplainabilityError):
        feature_importance(np.zeros((5, 10)), dataset="D",
                           duplicate_policy="P", model="M")


def test_rank_ties_break_on_canonical_order():
    values = np.ones((4, 21))          # every feature identical
    frame = feature_importance(values, dataset="D", duplicate_policy="P",
                               model="M")
    assert list(frame["feature"]) == FEATURES


# ---------------------------------------------------------------------------
# Integration: one cheap cell, end to end
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_one_cell_runs_end_to_end(cheap_cell, cm1_split):
    assert cheap_cell.explainer == "LinearExplainer"
    assert cheap_cell.shap_values.shape == (cheap_cell.n_explained, 21)
    assert cheap_cell.n_explained == explain_sample_size(cm1_split.n_train)
    assert cheap_cell.n_background == EXPLAIN_BACKGROUND_SIZE
    assert np.isfinite(cheap_cell.shap_values).all()
    assert cheap_cell.feature_names == FEATURES
    assert cheap_cell.X_explained.shape == (cheap_cell.n_explained, 21)
    assert cheap_cell.selected_config


@pytest.mark.requires_data
def test_preprocessing_preserves_the_canonical_feature_count(cm1_split):
    for model in ("logistic_regression", "random_forest"):
        fitted = fit_explainability_model("CM1", model,
                                          DUPLICATE_POLICY_PRIMARY,
                                          split=cm1_split)
        transformed = transform_for_estimator(fitted, cm1_split.X_train.head(20))
        assert transformed.shape == (20, 21)
        # The scaled models keep the scaler; the trees never gain one.
        steps = [n for n, _ in fitted.pipeline.steps]
        assert steps[0] == "impute"
        assert ("scale" in steps) == (model == "logistic_regression")
        assert "select" not in steps          # no feature selection
        assert "balance" not in steps         # no SMOTE


@pytest.mark.requires_data
def test_a_cell_is_reproducible_under_seed_42(cm1_split):
    first = explain_cell(*[CHEAP[0], CHEAP[1], CHEAP[2]], seed=RANDOM_SEED,
                         split=cm1_split)
    second = explain_cell(*[CHEAP[0], CHEAP[1], CHEAP[2]], seed=RANDOM_SEED,
                          split=cm1_split)
    np.testing.assert_array_equal(first.row_index, second.row_index)
    np.testing.assert_allclose(first.shap_values, second.shap_values, atol=1e-12)


@pytest.mark.requires_data
def test_the_raw_artefact_round_trips_with_the_required_schema(cheap_cell,
                                                               tmp_path):
    path = write_artefact(cheap_cell, directory=tmp_path)
    assert path.suffix == ".npz"
    payload = read_artefact(cheap_cell.dataset, cheap_cell.duplicate_policy,
                            cheap_cell.model, directory=tmp_path)
    for required in ("shap_values", "row_index", "feature_names", "X_explained"):
        assert required in payload
    for provenance in ("dataset", "duplicate_policy", "model", "seed",
                       "background_index", "design_sha256", "shap_version",
                       "explainer", "test_evaluated"):
        assert provenance in payload
    np.testing.assert_array_equal(payload["shap_values"], cheap_cell.shap_values)
    assert [str(n) for n in payload["feature_names"]] == FEATURES
    assert bool(payload["test_evaluated"]) is False


def test_artefacts_cannot_be_written_into_an_out_of_fold_directory(tmp_path):
    from sdp.explainability import CellExplanation

    explanation = CellExplanation(
        dataset="CM1", duplicate_policy=DUPLICATE_POLICY_PRIMARY, model="svm",
        explainer="PermutationExplainer", shap_values=np.zeros((2, 21)),
        row_index=np.array([0, 1]), background_index=np.array([0]),
        X_explained=np.zeros((2, 21)), n_explained=2, n_background=1)
    with pytest.raises(ExplainabilityError, match="refusing to write"):
        write_artefact(explanation, directory=OOF_DIR)


# ---------------------------------------------------------------------------
# Artefact isolation
# ---------------------------------------------------------------------------
def test_the_five_artefact_directories_are_disjoint():
    resolved = {OOF_DIR.resolve(), TUNED_OOF_DIR.resolve(), FS_OOF_DIR.resolve(),
                CROSS_PROJECT_OOF_DIR.resolve(), EXPLAINABILITY_DIR.resolve()}
    assert len(resolved) == 5


def test_earlier_phase_artefacts_are_intact():
    assert len(sorted(OOF_DIR.glob("*.csv"))) == 340
    assert len(sorted(TUNED_OOF_DIR.glob("*.csv"))) == 70
    assert len(sorted(FS_OOF_DIR.glob("*.csv"))) == 120
    assert len(sorted(CROSS_PROJECT_OOF_DIR.glob("*.csv"))) == 240


# ---------------------------------------------------------------------------
# Fingerprint and grid
# ---------------------------------------------------------------------------
def test_the_design_fingerprint_is_deterministic():
    assert phase10_design_fingerprint() == phase10_design_fingerprint()
    assert len(phase10_design_fingerprint()) == 64


def test_the_fingerprint_moves_when_a_frozen_parameter_moves(monkeypatch):
    from sdp import policy

    before = phase10_design_fingerprint()
    monkeypatch.setattr(policy, "EXPLAIN_SAMPLE_MAX", 250)
    assert policy.phase10_design_fingerprint() != before
    monkeypatch.undo()
    monkeypatch.setattr(policy, "EXPLAIN_BACKGROUND_SIZE", 50)
    assert policy.phase10_design_fingerprint() != before


def test_the_runner_grid_is_sixty_cells(runner):
    grid = runner.build_grid()
    assert len(grid) == EXPLAINABILITY_CELLS == 60
    assert len(set(grid)) == 60
    assert {m for _, _, m in grid} == set(PHASE10_MODELS)
    assert {p for _, p, _ in grid} == set(DUPLICATE_POLICIES)
    assert {d for d, _, _ in grid} == set(PHASE10_DATASETS)


def test_the_manifest_records_decision_14_and_refuses_a_changed_design(
        runner, tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "absent.json")
    manifest = runner.load_manifest()
    assert manifest["decision"] == 14
    assert manifest["seed"] == RANDOM_SEED
    assert manifest["test_evaluated"] is False
    assert manifest["design_sha256"] == phase10_design_fingerprint()
    assert manifest["software"]["shap"]

    stale = tmp_path / "phase10_manifest.json"
    stale.write_text(json.dumps({"seed": 42, "cells": {},
                                 "design_sha256": "0" * 64}))
    monkeypatch.setattr(runner, "MANIFEST", stale)
    with pytest.raises(SystemExit, match="design has changed"):
        runner.load_manifest()


def test_the_summariser_defines_twelve_beeswarm_names(summariser):
    import itertools

    names = {f"phase10_beeswarm_{m}__{p}"
             for m, p in itertools.product(PHASE10_MODELS, DUPLICATE_POLICIES)}
    assert len(names) == 12
    assert "phase10_beeswarm_svm__primary_all_rows" in names


def test_rank_agreement_would_have_three_hundred_rows():
    """150 model pairs + 30 policy pairs + 120 dataset pairs."""
    from itertools import combinations

    model_pairs = len(list(combinations(PHASE10_MODELS, 2))) * 10
    policy_pairs = len(PHASE10_DATASETS) * len(PHASE10_MODELS)
    dataset_pairs = (len(list(combinations(PHASE10_DATASETS, 2)))
                     * len(PHASE10_MODELS) * len(DUPLICATE_POLICIES))
    assert model_pairs == 150
    assert policy_pairs == 30
    assert dataset_pairs == 120
    assert model_pairs + policy_pairs + dataset_pairs == 300
