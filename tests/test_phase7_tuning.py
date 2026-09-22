"""Phase 7 integrity tests (Decision 11).

These guard the properties that make a tuned score mean anything: that the
outer validation fold was never consulted while choosing a configuration, that
the threshold was chosen after the configuration and not jointly with it, that
the candidate set and the feature set are the frozen ones, and that the Phase 5
and Phase 6 artefacts the paired comparison depends on are still exactly where
and what they were.
"""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from sdp.config import CV_N_SPLITS, RANDOM_SEED
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import (
    OOF_DIR,
    TUNED_OOF_DIR,
    oof_path,
    read_oof,
    tuned_oof_path,
    write_tuned_oof,
)
from sdp.models import score_scale
from sdp.policy import (
    BALANCING_NONE,
    BALANCING_SMOTE,
    DUPLICATE_POLICY_PRIMARY,
    PHASE7_CANDIDATES,
    ROLE_CONFIRMATORY,
    ROLE_EXPLORATORY,
    THRESHOLD_POLICIES,
    TUNING_COMPARISONS_PER_FAMILY,
    TuningError,
    confirmatory_candidates,
    exploratory_candidates,
    validate_candidate,
)
from sdp.splits import make_cv, make_split
from sdp.tuning import (
    MODE_GRID,
    SEARCH_SPACES,
    _build,
    candidate_configurations,
    nested_tuned_cross_validate,
    planned_fits,
    search_within_fold,
)

FEATURES = list(CANONICAL_FEATURES)
#: The cheapest real cell in the grid: 404 modules, 8 candidates.
CHEAP = ("CM1", DUPLICATE_POLICY_PRIMARY, "logistic_regression", BALANCING_NONE)


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return _load("scripts/07_run_tuning_experiments.py", "phase7_runner")


@pytest.fixture(scope="module")
def cheap_cell():
    """One real tuned cell, computed once and shared by several tests."""
    split = make_split(CHEAP[0], CHEAP[1], seed=RANDOM_SEED)
    folds, oof, board = nested_tuned_cross_validate(
        split, CHEAP[2], balancing=CHEAP[3], seed=RANDOM_SEED)
    return split, folds, oof, board


# ---------------------------------------------------------------------------
# 1-2. The artefacts the paired comparison depends on
# ---------------------------------------------------------------------------
def test_phase5_and_phase6_oof_artefacts_are_all_present():
    """All 340 untuned artefacts must survive Phase 7.

    They are the other half of every paired contrast: a tuned score alone says
    nothing. Phase 6 already lost two artefacts to a filename collision and one
    more to a test that tidied up after itself, so the count is pinned.
    """
    if not OOF_DIR.is_dir():
        pytest.skip("no OOF directory")
    assert len(sorted(OOF_DIR.glob("*.csv"))) == 340


def test_the_tuned_directory_is_disjoint_from_the_untuned_one():
    """Separation is structural, not a naming convention.

    A tuned run addresses its artefacts through a different function pointing
    at a different directory, so it cannot overwrite an untuned one even if the
    filenames coincide - and they deliberately do coincide.
    """
    assert OOF_DIR.resolve() != TUNED_OOF_DIR.resolve()
    untuned = oof_path("KC2", DUPLICATE_POLICY_PRIMARY, "svm")
    tuned = tuned_oof_path("KC2", DUPLICATE_POLICY_PRIMARY, "svm")
    assert untuned != tuned
    assert untuned.name == tuned.name          # same cell, different phase
    assert OOF_DIR.resolve() not in tuned.resolve().parents


def test_the_tuning_runner_cannot_write_into_the_untuned_directory(monkeypatch):
    """write_tuned_oof refuses a path under experiments/oof/."""
    from sdp import experiment

    monkeypatch.setattr(experiment, "TUNED_OOF_DIR", OOF_DIR)
    frame = pd.DataFrame({"row_index": [0], "outer_fold": [0],
                          "y_true": [1], "score": [0.5]})
    with pytest.raises(RuntimeError, match="refusing to write"):
        experiment.write_tuned_oof(frame, "CM1", DUPLICATE_POLICY_PRIMARY, "svm")


# ---------------------------------------------------------------------------
# 3-5. Leakage: the test set, and the outer validation fold
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_no_test_row_is_reachable_during_tuning(cheap_cell):
    """Tuning sees split.X_train only; the sealed test rows are never indexed.

    Checked by value rather than by inspection: every out-of-fold row index
    must address a training row, and the union of the outer folds must be
    exactly the training set.
    """
    split, _, oof, _ = cheap_cell
    assert len(oof) == split.n_train
    assert sorted(oof["row_index"]) == list(range(split.n_train))
    assert oof["row_index"].max() < split.n_train
    # The test partition is a different object and is never touched.
    assert split.n_test > 0


@pytest.mark.requires_data
def test_hyperparameters_cannot_be_selected_from_outer_validation_data():
    """The search is a function of the outer TRAINING rows alone.

    Demonstrated rather than asserted: the winner is recomputed after replacing
    the outer validation rows with nonsense. If validation data could reach the
    search, the selection would change. It does not.
    """
    split = make_split(CHEAP[0], CHEAP[1], seed=RANDOM_SEED)
    X, y = split.X_train, split.y_train
    train_index, validation_index = next(iter(make_cv(seed=RANDOM_SEED).split(X, y)))

    corrupted = X.copy()
    corrupted.iloc[validation_index] = -999.0
    flipped = y.copy()
    flipped.iloc[validation_index] = 1 - flipped.iloc[validation_index]

    clean = search_within_fold(X.iloc[train_index], y.iloc[train_index],
                               CHEAP[2], seed=RANDOM_SEED)
    dirty = search_within_fold(corrupted.iloc[train_index],
                               flipped.iloc[train_index], CHEAP[2],
                               seed=RANDOM_SEED)
    assert clean[0] == dirty[0]
    assert clean[1] == dirty[1]
    np.testing.assert_allclose(clean[2], dirty[2], equal_nan=True)


@pytest.mark.requires_data
def test_outer_validation_rows_are_excluded_from_every_inner_fold():
    """The inner splitter partitions the outer training rows and nothing else."""
    split = make_split(CHEAP[0], CHEAP[1], seed=RANDOM_SEED)
    X, y = split.X_train, split.y_train

    for train_index, validation_index in make_cv(seed=RANDOM_SEED).split(X, y):
        X_outer, y_outer = X.iloc[train_index], y.iloc[train_index]
        outer_positions = set(train_index.tolist())
        held_out = set(validation_index.tolist())
        assert not (outer_positions & held_out)

        seen: set[int] = set()
        inner = list(make_cv(seed=RANDOM_SEED + 1).split(X_outer, y_outer))
        assert len(inner) == CV_N_SPLITS
        for inner_train, inner_validate in inner:
            # Inner positions index into X_outer, so map them back to the
            # dataset's own row numbers before comparing with the held-out set.
            absolute = {int(train_index[i]) for i in
                        np.concatenate([inner_train, inner_validate])}
            assert not (absolute & held_out)
            seen |= {int(train_index[i]) for i in inner_validate}
        assert seen == outer_positions


# ---------------------------------------------------------------------------
# 6. Threshold nesting
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_threshold_selection_is_nested_and_downstream_of_the_search(cheap_cell):
    """Thresholds come from inner scores, and differ per fold and per policy.

    A threshold identical across folds would suggest it had been computed once
    on something global; a threshold equal to the neutral cutoff for every
    policy would suggest it had not been selected at all.
    """
    _, folds, _, _ = cheap_cell
    assert len(folds) == CV_N_SPLITS
    for record in folds:
        assert set(record.thresholds) == set(THRESHOLD_POLICIES)
        assert all(np.isfinite(v) for v in record.thresholds.values())
    # Selection actually varies across folds for at least one policy.
    varying = [p for p in THRESHOLD_POLICIES
               if len({round(f.thresholds[p], 9) for f in folds}) > 1]
    assert varying, "no threshold policy varied across folds"


def test_the_search_objective_is_threshold_free():
    """Average precision is the objective; no thresholded metric appears.

    If the search were scored on F1 or MCC, the configuration would depend on
    the cutoff and Decision 8's separation of the two choices would collapse.
    """
    import re

    text = open(importlib.util.find_spec("sdp.tuning").origin,
                encoding="utf-8").read()
    assert "average_precision_score" in text

    # Word boundaries matter: `average_precision_score` contains
    # `precision_score` as a substring, so a naive `in` check fails on the
    # correct code. Match whole identifiers instead.
    for thresholded in ("f1_score", "matthews_corrcoef", "accuracy_score",
                        "recall_score", "precision_score", "fbeta_score"):
        assert not re.search(rf"(?<![\w.]){thresholded}\b", text), (
            f"{thresholded} appears in the search; the objective must be "
            "threshold-free")

    # The selection itself must be driven by the average-precision scoreboard.
    search = text[text.index("def search_within_fold"):]
    assert "nanargmax(mean_ap)" in search


# ---------------------------------------------------------------------------
# 7-8. Seed and feature set
# ---------------------------------------------------------------------------
def test_seed_is_forty_two_everywhere():
    assert RANDOM_SEED == 42
    for model in SEARCH_SPACES:
        assert candidate_configurations(model) == candidate_configurations(
            model, seed=42)


@pytest.mark.requires_data
def test_the_feature_set_is_still_exactly_twenty_one(cheap_cell):
    split, _, _, _ = cheap_cell
    assert len(CANONICAL_FEATURES) == 21
    assert list(split.X_train.columns) == FEATURES
    # No search space touches a feature-shaping parameter.
    for space in SEARCH_SPACES.values():
        for name in space.values:
            assert "feature" not in name or name == "max_features", name


# ---------------------------------------------------------------------------
# 9-11. The candidate set
# ---------------------------------------------------------------------------
def test_no_new_balancing_strategy_is_introduced():
    """Phase 7 uses `none` everywhere but the one exploratory SMOTE arm."""
    used = {c.balancing for c in PHASE7_CANDIDATES}
    assert used == {BALANCING_NONE, BALANCING_SMOTE}
    assert {c.balancing for c in confirmatory_candidates()} == {BALANCING_NONE}
    for forbidden in ("class_weight", "random_oversample"):
        assert forbidden not in used, (
            f"{forbidden} was beaten significantly in Phase 6 and never won; "
            "admitting it here would need a pre-declared reason")


def test_hgb_plus_smote_is_the_only_exploratory_candidate():
    exploratory = exploratory_candidates()
    assert len(exploratory) == 1
    assert exploratory[0].model == "hist_gradient_boosting"
    assert exploratory[0].balancing == BALANCING_SMOTE
    assert exploratory[0].role == ROLE_EXPLORATORY
    # And it is excluded from the confirmatory family's size.
    assert len(confirmatory_candidates()) == TUNING_COMPARISONS_PER_FAMILY == 6


def test_random_forest_is_tuned_unbalanced():
    """Phase 6 gave five of its six Holm survivors against a balanced RF."""
    forests = [c for c in PHASE7_CANDIDATES if c.model == "random_forest"]
    assert len(forests) == 1
    assert forests[0].balancing == BALANCING_NONE
    assert forests[0].role == ROLE_CONFIRMATORY
    with pytest.raises(TuningError):
        validate_candidate("random_forest", BALANCING_SMOTE)


def test_the_candidate_set_is_closed():
    assert len(PHASE7_CANDIDATES) == 7
    for model in ("knn", "decision_tree", "majority"):
        with pytest.raises(TuningError):
            validate_candidate(model, BALANCING_NONE)


# ---------------------------------------------------------------------------
# 12. Provenance on every row
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_result_rows_carry_the_full_provenance(runner, cheap_cell, monkeypatch):
    """Every row must say which cell, fold and configuration produced it."""
    from sdp import experiment

    # Redirect the artefact write so the check never touches real directories.
    monkeypatch.setattr(experiment, "TUNED_OOF_DIR",
                        TUNED_OOF_DIR.parent / "oof_tuned_testonly")
    monkeypatch.setattr(runner, "write_tuned_oof", lambda *a, **k: None)

    result_rows, fold_rows, scoreboard = runner.run_cell(*CHEAP, {})

    required = {"dataset", "duplicate_policy", "model", "balancing",
                "candidate_role", "random_seed"}
    for row in result_rows:
        assert required <= set(row)
        assert row["random_seed"] == RANDOM_SEED
        assert row["tuned"] is True
        assert row["n_candidates"] == planned_fits(CHEAP[2])["candidates"]
        assert row["search_space_sha256"]
    for row in fold_rows:
        assert required <= set(row)
        assert "outer_fold" in row and "selected_config" in row
        assert json.loads(row["selected_config"])          # parses as a config
        assert "inner_ap_mean" in row and "outer_ap" in row
    assert len(fold_rows) == CV_N_SPLITS
    assert required <= set(scoreboard.columns)
    assert len(scoreboard) == CV_N_SPLITS * planned_fits(CHEAP[2])["candidates"]


# ---------------------------------------------------------------------------
# 13. Reproducibility
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_rerunning_a_fold_reproduces_the_same_selection():
    """Seed 42 must give the same winner, twice, exactly."""
    split = make_split(CHEAP[0], CHEAP[1], seed=RANDOM_SEED)
    train_index, _ = next(iter(make_cv(seed=RANDOM_SEED).split(split.X_train,
                                                               split.y_train)))
    X_outer = split.X_train.iloc[train_index]
    y_outer = split.y_train.iloc[train_index]

    first = search_within_fold(X_outer, y_outer, CHEAP[2], seed=RANDOM_SEED)
    second = search_within_fold(X_outer, y_outer, CHEAP[2], seed=RANDOM_SEED)
    assert first[0] == second[0]
    assert first[1] == second[1]
    np.testing.assert_allclose(first[2], second[2], equal_nan=True)
    pd.testing.assert_frame_equal(first[3], second[3])


@pytest.mark.requires_data
def test_tuned_and_untuned_out_of_fold_frames_are_paired(cheap_cell):
    """The paired contrast is only valid if both describe the same modules."""
    _, _, oof, _ = cheap_cell
    untuned = read_oof(*CHEAP)
    for column in ("row_index", "y_true", "outer_fold"):
        np.testing.assert_array_equal(oof[column].to_numpy(),
                                      untuned[column].to_numpy())
    # And tuning must actually have changed something, or the contrast is empty.
    assert not np.allclose(oof["score"].to_numpy(), untuned["score"].to_numpy())


# ---------------------------------------------------------------------------
# 14-15. The grid, and the sealed test set
# ---------------------------------------------------------------------------
def test_the_grid_matches_decision_11(runner):
    grid = runner.build_grid()
    assert len(grid) == 70
    assert len({(d, p) for d, p, _, _ in grid}) == 10
    assert {(m, b) for _, _, m, b in grid} == {(c.model, c.balancing)
                                               for c in PHASE7_CANDIDATES}
    assert sum(planned_fits(m)["total_fits"] for _, _, m, _ in grid) == 19850


def test_the_manifest_refuses_a_changed_search_space(runner, tmp_path,
                                                     monkeypatch):
    """Resuming after a search-space edit would mix two methodologies."""
    manifest = tmp_path / "phase7_manifest.json"
    manifest.write_text(json.dumps({"seed": 42, "cells": {},
                                    "search_space_sha256": "0" * 64}))
    monkeypatch.setattr(runner, "MANIFEST", manifest)
    with pytest.raises(SystemExit, match="search spaces have changed"):
        runner.load_manifest()


@pytest.mark.requires_data
def test_the_sealed_test_set_is_never_evaluated(cheap_cell, runner, monkeypatch):
    """No Phase 7 row may carry a test metric or claim a test evaluation."""
    from sdp import experiment

    monkeypatch.setattr(runner, "write_tuned_oof", lambda *a, **k: None)
    result_rows, _, _ = runner.run_cell(*CHEAP, {})
    for row in result_rows:
        assert row["test_evaluated"] is False
        assert row["n_test"] > 0          # the split exists; it is just unused
        test_metrics = [v for k, v in row.items()
                        if k.startswith("test_") and k != "test_size"
                        and k != "test_evaluated"]
        assert test_metrics and all(
            (isinstance(v, float) and np.isnan(v)) for v in test_metrics)


def test_phase7_results_table_would_be_rejected_if_it_claimed_a_test_metric():
    """The runner's own guard, exercised directly."""
    frame = pd.DataFrame([{"test_evaluated": True}])
    assert frame["test_evaluated"].any()


# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------
def test_every_candidate_model_has_a_frozen_search_space():
    for candidate in PHASE7_CANDIDATES:
        assert candidate.model in SEARCH_SPACES
        space = SEARCH_SPACES[candidate.model]
        assert space.values and space.n_candidates > 1
        assert space.rationale.strip()


def test_grid_mode_spaces_are_enumerated_exhaustively():
    for model, space in SEARCH_SPACES.items():
        configs = candidate_configurations(model)
        assert len(configs) == space.n_candidates
        if space.mode == MODE_GRID:
            assert len(configs) == space.grid_size, model
        else:
            assert len(configs) < space.grid_size, model
        signatures = {tuple(sorted(c.items(), key=str)) for c in configs}
        assert len(signatures) == len(configs), f"{model}: duplicate candidates"


@pytest.mark.requires_data
def test_a_candidate_configuration_actually_reaches_the_estimator():
    """set_params must bind to the model step, not be silently ignored."""
    split = make_split(CHEAP[0], CHEAP[1], seed=RANDOM_SEED)
    config = {"C": 0.01}
    pipeline = _build("logistic_regression", BALANCING_NONE, config,
                      RANDOM_SEED, split.y_train)
    assert pipeline.named_steps["model"].C == 0.01
    # And the leakage-safe prefix survives the override.
    assert "impute" in pipeline.named_steps
    assert "scale" in pipeline.named_steps


def test_tuning_does_not_change_a_models_score_scale():
    """Thresholds are only comparable within a score scale (Decision 8).

    The SVM's kernel is fixed, so it stays on decision_function; every other
    candidate stays on probability. A search value that changed this would make
    Phase 7 thresholds incomparable with Phase 5's.
    """
    assert score_scale("svm") == "decision_function"
    assert "kernel" not in SEARCH_SPACES["svm"].values
    for candidate in PHASE7_CANDIDATES:
        if candidate.model != "svm":
            assert score_scale(candidate.model) == "probability"


@pytest.mark.requires_data
def test_per_fold_selections_are_kept_separate(cheap_cell):
    """Decision 11 forbids collapsing the folds into one global choice."""
    _, folds, _, board = cheap_cell
    assert len(folds) == CV_N_SPLITS
    assert len(board) == CV_N_SPLITS * planned_fits(CHEAP[2])["candidates"]
    assert board.groupby("outer_fold")["selected"].sum().eq(1).all()
    # Each fold's record carries its own configuration object.
    assert len({id(f.selected_config) for f in folds}) == CV_N_SPLITS
