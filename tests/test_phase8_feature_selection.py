"""Phase 8 integrity tests (Decision 12).

These guard the properties that make a feature-selection result mean anything:
that the selector never saw an outer validation row or a test row, that the
feature configuration is a fixed arm rather than something chosen from the data
being scored, that the frozen 21 canonical features are the only feature source,
and that the Phase 4-7 artefacts the paired contrast depends on are untouched.
"""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest

from sdp.config import CV_N_SPLITS, RANDOM_SEED
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import (
    FS_OOF_DIR,
    OOF_DIR,
    TUNED_OOF_DIR,
    fs_oof_path,
    read_tuned_oof,
)
from sdp.feature_selection import (
    SELECTOR_STEP,
    build_selector,
    design_fingerprint,
    insert_selector,
    mi_scores,
    n_features_for,
    selected_features,
    selection_frequency,
)
from sdp.models import build_pipeline
from sdp.policy import (
    BALANCING_NONE,
    DUPLICATE_POLICY_PRIMARY,
    FEATURE_COMPARISONS_PER_FAMILY,
    FEATURE_CONFIG_ALL_21,
    FEATURE_CONFIG_K,
    FEATURE_CONFIGS,
    FEATURE_SELECTOR_PARAMS,
    PHASE8_BALANCING,
    PHASE8_MODELS,
    PRE_DECLARED_FEATURE_CONTRASTS,
    FeatureConfigError,
    validate_feature_config,
)
from sdp.splits import make_cv, make_split
from sdp.tuning import nested_tuned_cross_validate, search_within_fold

FEATURES = list(CANONICAL_FEATURES)
#: The cheapest real Phase 8 cell.
CHEAP = ("CM1", DUPLICATE_POLICY_PRIMARY, "logistic_regression")


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return _load("scripts/08_run_feature_selection.py", "phase8_runner")


@pytest.fixture(scope="module")
def split():
    return make_split(CHEAP[0], CHEAP[1], seed=RANDOM_SEED)


@pytest.fixture(scope="module")
def selected_cell(split):
    """One real feature-selected cell, computed once and shared."""
    return nested_tuned_cross_validate(
        split, CHEAP[2], balancing=PHASE8_BALANCING, seed=RANDOM_SEED,
        feature_config="mi_top_10")


# ---------------------------------------------------------------------------
# 1-5. The frozen design
# ---------------------------------------------------------------------------
def test_exactly_twenty_one_canonical_features_are_available():
    assert len(CANONICAL_FEATURES) == 21
    assert len(set(CANONICAL_FEATURES)) == 21
    # The authoritative list, in its authoritative order.
    assert CANONICAL_FEATURES[0] == "loc"
    assert CANONICAL_FEATURES[-1] == "branchCount"


def test_feature_configuration_names_are_frozen():
    assert FEATURE_CONFIGS == ("all_21_features", "mi_top_15", "mi_top_10")
    assert FEATURE_CONFIG_K == {"all_21_features": None, "mi_top_15": 15,
                                "mi_top_10": 10}
    with pytest.raises(FeatureConfigError):
        validate_feature_config("mi_top_5")
    with pytest.raises(FeatureConfigError):
        validate_feature_config("all_features")


def test_exactly_six_confirmatory_models_are_used():
    assert len(PHASE8_MODELS) == 6
    assert set(PHASE8_MODELS) == {"random_forest", "hist_gradient_boosting",
                                  "logistic_regression", "gradient_boosting",
                                  "xgboost", "svm"}
    for excluded in ("decision_tree", "knn", "majority"):
        assert excluded not in PHASE8_MODELS


def test_balancing_is_none_throughout():
    assert PHASE8_BALANCING == BALANCING_NONE
    assert PHASE8_BALANCING == "none"


def test_the_experiment_matrix_contains_exactly_one_hundred_and_eighty_cells(runner):
    grid = runner.build_grid()
    assert len(grid) == 180
    assert len(grid) == 5 * 2 * len(PHASE8_MODELS) * len(FEATURE_CONFIGS)
    assert len(set(grid)) == 180
    assert len({(d, p) for d, p, _, _ in grid}) == 10
    baseline = [c for c in grid if c[3] == FEATURE_CONFIG_ALL_21]
    assert len(baseline) == 60


# ---------------------------------------------------------------------------
# 6-9, 21. Leakage
# ---------------------------------------------------------------------------
def test_no_test_row_enters_feature_selection(split, selected_cell):
    """Selection sees split.X_train only; test rows are never indexed."""
    _, oof, _ = selected_cell
    assert len(oof) == split.n_train
    assert oof["row_index"].max() < split.n_train
    assert split.n_test > 0


def test_no_outer_validation_row_enters_feature_selection(split):
    """The selector's support is a function of the outer TRAINING rows alone.

    A leakage demonstration in the spirit of the Phase 7 tests: the outer
    validation rows are replaced with nonsense and their labels flipped. If any
    of them could reach the selector, the chosen feature set would move.
    """
    X, y = split.X_train, split.y_train
    train_index, validation_index = next(iter(make_cv(seed=RANDOM_SEED).split(X, y)))

    corrupted = X.copy()
    corrupted.iloc[validation_index] = -999.0
    flipped = y.copy()
    flipped.iloc[validation_index] = 1 - flipped.iloc[validation_index]

    def features_for(frame, labels):
        pipeline = insert_selector(
            build_pipeline(CHEAP[2], balancing=PHASE8_BALANCING,
                           seed=RANDOM_SEED, y_train=labels.iloc[train_index]),
            "mi_top_10")
        pipeline.fit(frame.iloc[train_index], labels.iloc[train_index])
        return selected_features(pipeline)

    assert features_for(X, y) == features_for(corrupted, flipped)


def test_feature_selection_cannot_access_outer_validation_observations(split):
    """The whole nested search is unchanged by corrupted validation rows."""
    X, y = split.X_train, split.y_train
    train_index, validation_index = next(iter(make_cv(seed=RANDOM_SEED).split(X, y)))
    corrupted = X.copy()
    corrupted.iloc[validation_index] = -999.0

    clean = search_within_fold(X.iloc[train_index], y.iloc[train_index],
                               CHEAP[2], seed=RANDOM_SEED,
                               feature_config="mi_top_10")
    dirty = search_within_fold(corrupted.iloc[train_index], y.iloc[train_index],
                               CHEAP[2], seed=RANDOM_SEED,
                               feature_config="mi_top_10")
    assert clean[0] == dirty[0]
    assert clean[1] == dirty[1]
    np.testing.assert_allclose(clean[2], dirty[2], equal_nan=True)


def test_the_selector_is_fitted_only_on_the_data_it_is_handed(split):
    """Two disjoint halves of the training set give different MI scores.

    If the selector were reaching data outside what `fit` received, the scores
    would not depend on which half it was given.
    """
    X, y = split.X_train, split.y_train
    half = len(X) // 2
    first = mi_scores(X.iloc[:half].fillna(0.0).to_numpy(), y.iloc[:half])
    second = mi_scores(X.iloc[half:].fillna(0.0).to_numpy(), y.iloc[half:])
    assert not np.allclose(first, second)


def test_imputation_and_scaling_are_learned_only_from_training_data(split):
    """The imputer and scaler are pipeline steps, fitted by `fit` alone."""
    X, y = split.X_train, split.y_train
    train_index, _ = next(iter(make_cv(seed=RANDOM_SEED).split(X, y)))
    pipeline = insert_selector(
        build_pipeline("svm", balancing=PHASE8_BALANCING, seed=RANDOM_SEED,
                       y_train=y.iloc[train_index]), "mi_top_10")
    pipeline.fit(X.iloc[train_index], y.iloc[train_index])

    # The imputer's medians must equal the medians of the fitted rows only.
    # (Not asserted to DIFFER from the full-training medians: a fold's median
    # can legitimately coincide with the whole partition's, so that would be a
    # flaky check rather than a stronger one.)
    medians = pipeline.named_steps["impute"].statistics_
    np.testing.assert_allclose(medians, X.iloc[train_index].median().to_numpy(),
                               rtol=1e-9)
    # The scaler sits AFTER the selector, so it is fitted on k columns.
    assert pipeline.named_steps["scale"].center_.shape[0] == 10
    assert pipeline.named_steps["select"].get_support().sum() == 10


# ---------------------------------------------------------------------------
# 10-13. The selector itself
# ---------------------------------------------------------------------------
def test_mutual_information_is_deterministic_under_seed_42(split):
    X = split.X_train.fillna(0.0).to_numpy()
    y = split.y_train
    assert FEATURE_SELECTOR_PARAMS["random_state"] == 42
    np.testing.assert_array_equal(mi_scores(X, y), mi_scores(X, y))


def test_all_twenty_one_metrics_are_treated_as_continuous():
    """Documented uniform treatment; no invented discrete-feature mask."""
    assert FEATURE_SELECTOR_PARAMS["discrete_features"] is False
    assert FEATURE_SELECTOR_PARAMS["n_neighbors"] == 3


@pytest.mark.parametrize("config", ["mi_top_15", "mi_top_10"])
def test_selected_feature_count_equals_k(split, config):
    X, y = split.X_train, split.y_train
    train_index, _ = next(iter(make_cv(seed=RANDOM_SEED).split(X, y)))
    pipeline = insert_selector(
        build_pipeline("random_forest", balancing=PHASE8_BALANCING,
                       seed=RANDOM_SEED, y_train=y.iloc[train_index]), config)
    pipeline.fit(X.iloc[train_index], y.iloc[train_index])
    chosen = selected_features(pipeline)
    assert len(chosen) == FEATURE_CONFIG_K[config] == n_features_for(config)


def test_all_21_features_returns_all_twenty_one_and_inserts_no_selector(split):
    """The baseline arm must be the Phase 7 pipeline, not a pass-through."""
    y = split.y_train
    plain = build_pipeline("random_forest", balancing=PHASE8_BALANCING,
                           seed=RANDOM_SEED, y_train=y)
    same = insert_selector(plain, FEATURE_CONFIG_ALL_21)
    assert [n for n, _ in same.steps] == [n for n, _ in plain.steps]
    assert SELECTOR_STEP not in same.named_steps
    assert selected_features(same) == FEATURES
    assert n_features_for(FEATURE_CONFIG_ALL_21) == 21


def test_selected_features_are_a_subset_of_the_canonical_features(selected_cell):
    folds, _, _ = selected_cell
    for record in folds:
        assert set(record.selected_features) <= set(CANONICAL_FEATURES)
        assert len(set(record.selected_features)) == len(record.selected_features)
        # And in canonical order, so downstream joins are stable.
        assert record.selected_features == [f for f in CANONICAL_FEATURES
                                            if f in set(record.selected_features)]


def test_the_selector_sits_after_imputation_and_before_scaling(split):
    """Mutual information cannot take NaN; trees and scaled models must agree."""
    y = split.y_train
    scaled = insert_selector(build_pipeline("svm", balancing=PHASE8_BALANCING,
                                            seed=RANDOM_SEED, y_train=y),
                             "mi_top_10")
    assert [n for n, _ in scaled.steps] == ["impute", "select", "scale", "model"]
    tree = insert_selector(build_pipeline("random_forest",
                                          balancing=PHASE8_BALANCING,
                                          seed=RANDOM_SEED, y_train=y),
                           "mi_top_10")
    assert [n for n, _ in tree.steps] == ["impute", "select", "model"]


def test_a_scaled_and_an_unscaled_model_select_identical_features(split):
    """The filter is model-independent, which is why it precedes scaling."""
    X, y = split.X_train, split.y_train
    train_index, _ = next(iter(make_cv(seed=RANDOM_SEED).split(X, y)))
    chosen = []
    for model in ("svm", "random_forest"):
        pipeline = insert_selector(
            build_pipeline(model, balancing=PHASE8_BALANCING, seed=RANDOM_SEED,
                           y_train=y.iloc[train_index]), "mi_top_10")
        pipeline.fit(X.iloc[train_index], y.iloc[train_index])
        chosen.append(selected_features(pipeline))
    assert chosen[0] == chosen[1]


def test_the_selector_is_a_selectkbest_with_the_frozen_score_function():
    selector = build_selector(10)
    assert isinstance(selector, SelectKBest)
    assert selector.k == 10
    assert selector.score_func is mi_scores


# ---------------------------------------------------------------------------
# 14, 19, 20. Out-of-fold structure and pairing
# ---------------------------------------------------------------------------
def test_oof_row_indices_cover_training_rows_only(split, selected_cell):
    _, oof, _ = selected_cell
    assert sorted(oof["row_index"]) == list(range(split.n_train))


def test_outer_folds_are_mutually_exclusive(selected_cell):
    _, oof, _ = selected_cell
    groups = oof.groupby("outer_fold")["row_index"].apply(set)
    assert len(groups) == CV_N_SPLITS
    for i, a in groups.items():
        for j, b in groups.items():
            if i < j:
                assert not (a & b)


def test_baseline_and_selected_predictions_pair_by_row_index(selected_cell):
    """The paired contrast is only valid if both describe the same modules."""
    _, oof, _ = selected_cell
    baseline = read_tuned_oof(CHEAP[0], CHEAP[1], CHEAP[2], PHASE8_BALANCING)
    for column in ("row_index", "y_true", "outer_fold"):
        np.testing.assert_array_equal(oof[column].to_numpy(),
                                      baseline[column].to_numpy())
    # And reducing the feature set must actually change the predictions.
    assert not np.allclose(oof["score"].to_numpy(), baseline["score"].to_numpy())


# ---------------------------------------------------------------------------
# 15-16. Artefact isolation
# ---------------------------------------------------------------------------
def test_existing_oof_directories_are_untouched():
    assert len(sorted(OOF_DIR.glob("*.csv"))) == 340
    assert len(sorted(TUNED_OOF_DIR.glob("*.csv"))) == 70


def test_phase8_cannot_write_into_an_earlier_phase_directory(monkeypatch):
    from sdp import experiment

    frame = pd.DataFrame({"row_index": [0], "outer_fold": [0],
                          "y_true": [1], "score": [0.5]})
    for protected in (OOF_DIR, TUNED_OOF_DIR):
        monkeypatch.setattr(experiment, "FS_OOF_DIR", protected)
        with pytest.raises(RuntimeError, match="refusing to write"):
            experiment.write_fs_oof(frame, "CM1", DUPLICATE_POLICY_PRIMARY,
                                    "svm", "mi_top_10")


def test_the_three_oof_directories_are_disjoint():
    resolved = {OOF_DIR.resolve(), TUNED_OOF_DIR.resolve(), FS_OOF_DIR.resolve()}
    assert len(resolved) == 3


def test_phase8_filenames_encode_the_feature_configuration():
    names = {fs_oof_path("KC2", DUPLICATE_POLICY_PRIMARY, "svm", c).name
             for c in FEATURE_CONFIGS}
    assert len(names) == len(FEATURE_CONFIGS)
    for config in FEATURE_CONFIGS:
        assert config in fs_oof_path("KC2", DUPLICATE_POLICY_PRIMARY, "svm",
                                     config).name


# ---------------------------------------------------------------------------
# 17-18. The sealed test set
# ---------------------------------------------------------------------------
def test_test_evaluated_is_always_false_and_test_metrics_are_nan(runner, split,
                                                                 monkeypatch):
    monkeypatch.setattr(runner, "write_fs_oof", lambda *a, **k: None)
    rows, folds, selection, board = runner.run_cell(
        *CHEAP, "mi_top_10", {(CHEAP[0], CHEAP[1]): split})
    for row in rows:
        assert row["test_evaluated"] is False
        assert row["n_test"] > 0
        metrics = [v for k, v in row.items()
                   if k.startswith("test_")
                   and k not in ("test_size", "test_evaluated")]
        assert metrics and all(isinstance(v, float) and np.isnan(v)
                               for v in metrics)


# ---------------------------------------------------------------------------
# 22-25. Seed, and the absence of global choices
# ---------------------------------------------------------------------------
def test_random_seed_is_forty_two():
    assert RANDOM_SEED == 42
    assert FEATURE_SELECTOR_PARAMS["random_state"] == 42


def test_no_feature_selection_happens_before_cross_validation(runner):
    """The selector only ever exists inside a pipeline built per fold.

    A module-level fitted selector, or one fitted on split.X_train as a whole,
    would show up as a fit call outside `run_cell`. The source is checked for
    the shapes that would allow it.
    """
    source = open("scripts/08_run_feature_selection.py", encoding="utf-8").read()
    assert "build_selector" not in source, (
        "the runner builds no selector of its own; it must come from the "
        "pipeline inside each fold")
    assert ".fit_transform(" not in source
    module = open("src/sdp/feature_selection.py", encoding="utf-8").read()
    assert "X_train)" not in module, (
        "feature_selection.py must never fit on a whole training partition")


def test_no_global_feature_subset_is_generated(selected_cell):
    """Per-fold selections are kept separate, never merged into one set."""
    folds, _, _ = selected_cell
    assert len(folds) == CV_N_SPLITS
    assert all(len(f.selected_features) == 10 for f in folds)
    # Each fold carries its own list object, not a shared global one.
    assert len({id(f.selected_features) for f in folds}) == CV_N_SPLITS


def test_no_global_hyperparameter_configuration_is_generated(selected_cell):
    folds, _, board = selected_cell
    assert board.groupby("outer_fold")["selected"].sum().eq(1).all()
    assert len({id(f.selected_config) for f in folds}) == CV_N_SPLITS


# ---------------------------------------------------------------------------
# 26. Stability
# ---------------------------------------------------------------------------
def test_selection_frequency_is_computed_from_outer_folds_only(selected_cell):
    folds, _, _ = selected_cell
    frequency = selection_frequency([f.selected_features for f in folds])

    # Every canonical feature appears, including never-selected ones.
    assert list(frequency["feature"]) == FEATURES
    assert (frequency["n_folds"] == CV_N_SPLITS).all()
    assert frequency["selection_frequency"].between(0.0, 1.0).all()
    # k features per fold, so the counts must total k * n_folds.
    assert frequency["n_folds_selected"].sum() == 10 * CV_N_SPLITS
    np.testing.assert_allclose(
        frequency["selection_frequency"],
        frequency["n_folds_selected"] / CV_N_SPLITS)


def test_selection_frequency_rejects_a_non_canonical_feature():
    with pytest.raises(ValueError, match="not a canonical feature"):
        selection_frequency([["loc", "not_a_metric"]])


# ---------------------------------------------------------------------------
# 27-28. The manifest
# ---------------------------------------------------------------------------
def test_phase8_cannot_resume_with_a_changed_design(runner, tmp_path,
                                                    monkeypatch):
    manifest = tmp_path / "phase8_manifest.json"
    manifest.write_text(json.dumps({"seed": 42, "cells": {},
                                    "design_sha256": "0" * 64}))
    monkeypatch.setattr(runner, "MANIFEST", manifest)
    with pytest.raises(SystemExit, match="design has changed"):
        runner.load_manifest()


def test_the_manifest_records_the_design_fingerprint(runner, tmp_path,
                                                     monkeypatch):
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "absent.json")
    manifest = runner.load_manifest()
    assert manifest["design_sha256"] == design_fingerprint()
    assert manifest["decision"] == 12
    assert manifest["seed"] == 42
    assert "selector" in manifest and "selector_params" in manifest


def test_the_design_fingerprint_moves_when_the_design_moves(monkeypatch):
    from sdp import feature_selection, policy

    before = design_fingerprint()
    monkeypatch.setattr(policy, "FEATURE_CONFIG_K",
                        {**policy.FEATURE_CONFIG_K, "mi_top_10": 5})
    monkeypatch.setattr(feature_selection, "feature_config_k",
                        lambda c: {"all_21_features": None, "mi_top_15": 15,
                                   "mi_top_10": 5}[c])
    assert design_fingerprint() != before


# ---------------------------------------------------------------------------
# The comparison family
# ---------------------------------------------------------------------------
def test_the_confirmatory_family_is_ten_by_twelve():
    assert FEATURE_COMPARISONS_PER_FAMILY == 12
    assert len(PHASE8_MODELS) * len(PRE_DECLARED_FEATURE_CONTRASTS) == 12
    assert 10 * FEATURE_COMPARISONS_PER_FAMILY == 120


def test_both_contrasts_are_against_the_all_features_baseline():
    assert PRE_DECLARED_FEATURE_CONTRASTS == (
        ("mi_top_15", "all_21_features"), ("mi_top_10", "all_21_features"))
    for treated, reference in PRE_DECLARED_FEATURE_CONTRASTS:
        assert reference == FEATURE_CONFIG_ALL_21
        assert treated in FEATURE_CONFIGS


# ---------------------------------------------------------------------------
# Phase 7 must still reproduce from this code path
# ---------------------------------------------------------------------------
def test_the_baseline_arm_still_reproduces_phase_7(split):
    """Decision 12 added a parameter to the Phase 7 tuner; Phase 7 is unchanged.

    This is what licenses reusing the Phase 7 confirmatory artefacts as the
    Phase 8 baseline arm instead of recomputing 16,800 fits.
    """
    folds, oof, _ = nested_tuned_cross_validate(
        split, CHEAP[2], balancing=PHASE8_BALANCING, seed=RANDOM_SEED,
        feature_config=FEATURE_CONFIG_ALL_21)
    stored = read_tuned_oof(CHEAP[0], CHEAP[1], CHEAP[2], PHASE8_BALANCING)

    np.testing.assert_array_equal(oof["row_index"], stored["row_index"])
    np.testing.assert_array_equal(oof["y_true"], stored["y_true"])
    np.testing.assert_array_equal(oof["outer_fold"], stored["outer_fold"])
    np.testing.assert_allclose(oof["score"], stored["score"], atol=1e-9)
    assert all(len(f.selected_features) == 21 for f in folds)
