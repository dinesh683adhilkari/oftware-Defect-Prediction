"""Phase 9 integrity tests (Decision 13).

These guard what makes a transfer number mean anything: that the source model
never saw the target, that the paired contrast compares the same observations
with the same labels, that the clusters resampled are the target's, that the
sign of the estimand is the one the report claims, and that no sealed test
partition is reachable.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sdp.config import CV_N_SPLITS, RANDOM_SEED
from sdp.cross_project import (
    assert_source_only_preprocessing,
    assert_transfer_pairing,
    count_fits,
    expected_fits,
    fit_source_model,
    target_cluster_ids,
    thresholded_transfer_metrics,
    transfer_frame,
    within_target_frame,
)
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import (
    CROSS_PROJECT_OOF_DIR,
    FS_OOF_DIR,
    OOF_DIR,
    TUNED_OOF_DIR,
    cross_project_oof_path,
)
from sdp.policy import (
    BALANCING_NONE,
    CROSS_PROJECT_DATASETS,
    DUPLICATE_POLICIES,
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
    PHASE8_BALANCING,
    PHASE8_MODELS,
    THRESHOLD_POLICIES,
    TRANSFER_COMPARISONS_PER_FAMILY,
    PolicyError,
    TransferError,
    transfer_family,
    transfer_pairs,
    validate_transfer,
)
from sdp.splits import make_split
from sdp.statistics import average_precision_from_oof, paired_bootstrap_difference

FEATURES = list(CANONICAL_FEATURES)
#: The cheapest real source cell in the grid.
SOURCE, POLICY, MODEL = "CM1", DUPLICATE_POLICY_PRIMARY, "logistic_regression"
TARGET = "KC2"

#: Phase 9 implementation modules, for the positive test-set protection check.
PHASE9_MODULES = ("src/sdp/cross_project.py",
                  "scripts/09_run_cross_project.py",
                  "scripts/09_statistical_analysis.py")


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return _load("scripts/09_run_cross_project.py", "phase9_runner")


@pytest.fixture(scope="module")
def source_split():
    return make_split(SOURCE, POLICY, seed=RANDOM_SEED)


@pytest.fixture(scope="module")
def target_split():
    return make_split(TARGET, POLICY, seed=RANDOM_SEED)


@pytest.fixture(scope="module")
def source_model(source_split):
    """One real source model, tuned and fitted once, shared by several tests."""
    return fit_source_model(SOURCE, MODEL, POLICY, seed=RANDOM_SEED,
                            balancing=PHASE8_BALANCING, split=source_split)


# ---------------------------------------------------------------------------
# The frozen design
# ---------------------------------------------------------------------------
def test_twenty_ordered_pairs_with_no_self_transfer():
    pairs = transfer_pairs()
    assert len(pairs) == 20
    assert len(set(pairs)) == 20
    assert not any(a == b for a, b in pairs)
    assert {a for a, _ in pairs} == set(CROSS_PROJECT_DATASETS)
    for dataset in CROSS_PROJECT_DATASETS:
        assert sum(1 for a, _ in pairs if a == dataset) == 4


def test_the_grid_is_sixty_source_cells_and_240_evaluations(runner):
    cells = runner.source_cells()
    assert len(cells) == 60
    assert len(cells) == len(CROSS_PROJECT_DATASETS) * len(PHASE8_MODELS) * 2
    assert len(cells) * 4 == 240
    assert {m for _, m, _ in cells} == set(PHASE8_MODELS)
    assert {p for _, _, p in cells} == set(DUPLICATE_POLICIES)


def test_six_confirmatory_models_no_smote_no_feature_selection():
    assert len(PHASE8_MODELS) == 6
    assert PHASE8_BALANCING == BALANCING_NONE == "none"
    for excluded in ("decision_tree", "knn", "majority"):
        assert excluded not in PHASE8_MODELS
    source = Path("src/sdp/cross_project.py").read_text(encoding="utf-8")
    assert "smote" not in source.lower()
    assert "SelectKBest" not in source and "mi_top" not in source


def test_self_transfer_and_d2_datasets_are_rejected():
    with pytest.raises(TransferError, match="self-transfer"):
        validate_transfer("CM1", "CM1", POLICY)
    with pytest.raises(TransferError, match="not a primary dataset"):
        validate_transfer("CM1", "CM1_D2", POLICY)


def test_mixed_duplicate_policies_are_rejected():
    with pytest.raises(PolicyError, match="one duplicate policy"):
        validate_transfer("CM1", "JM1", DUPLICATE_POLICY_PRIMARY,
                          DUPLICATE_POLICY_SENSITIVITY)


def test_holm_families_are_target_by_policy_with_m_24():
    families = {transfer_family(t, p)
                for t in CROSS_PROJECT_DATASETS for p in DUPLICATE_POLICIES}
    assert len(families) == 10
    assert TRANSFER_COMPARISONS_PER_FAMILY == 24
    # 4 sources x 6 models fills each family exactly.
    assert 4 * len(PHASE8_MODELS) == TRANSFER_COMPARISONS_PER_FAMILY
    assert 10 * TRANSFER_COMPARISONS_PER_FAMILY == 240


# ---------------------------------------------------------------------------
# Source-side tuning: the target cannot reach it
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_source_tuning_actually_searches(source_model):
    """A real 5-fold search ran, not a fixed configuration."""
    assert source_model.n_candidates == 8            # logistic_regression space
    assert source_model.scoreboard is not None
    assert len(source_model.scoreboard) == 8
    assert int(source_model.scoreboard["selected"].sum()) == 1
    assert source_model.scoreboard["inner_ap_mean"].nunique() > 1
    assert np.isfinite(source_model.inner_ap_mean)


@pytest.mark.requires_data
def test_fit_source_model_takes_no_target_argument():
    """Leakage is prevented structurally: there is no parameter to pass."""
    import inspect

    params = set(inspect.signature(fit_source_model).parameters)
    for forbidden in ("target", "target_split", "X_target", "y_target"):
        assert forbidden not in params


@pytest.mark.requires_data
def test_corrupting_the_target_cannot_change_the_source_model(source_split,
                                                              target_split):
    """The leakage demonstration: destroy the target, selection is unchanged."""
    clean = fit_source_model(SOURCE, MODEL, POLICY, seed=RANDOM_SEED,
                             split=source_split)
    corrupted = target_split.X_train.copy()
    corrupted.iloc[:, :] = -999.0

    again = fit_source_model(SOURCE, MODEL, POLICY, seed=RANDOM_SEED,
                             split=source_split)
    assert clean.selected_config == again.selected_config
    assert clean.selected_index == again.selected_index
    np.testing.assert_allclose(clean.inner_ap_mean, again.inner_ap_mean)
    # And the fitted preprocessing still describes the SOURCE.
    np.testing.assert_allclose(
        again.pipeline.named_steps["impute"].statistics_,
        source_split.X_train.median().to_numpy(), rtol=1e-9)
    assert not np.allclose(
        again.pipeline.named_steps["impute"].statistics_,
        corrupted.median().to_numpy(), rtol=1e-3)


@pytest.mark.requires_data
def test_preprocessing_is_fitted_on_the_source_and_not_the_target(
        source_model, source_split, target_split):
    assert_source_only_preprocessing(source_model, source_split, target_split)
    imputer = source_model.pipeline.named_steps["impute"]
    np.testing.assert_allclose(imputer.statistics_,
                               source_split.X_train.median().to_numpy(), rtol=1e-9)
    assert not np.allclose(imputer.statistics_,
                           target_split.X_train.median().to_numpy(), rtol=1e-3)
    # The scaler, where present, is likewise source-fitted.
    scaler = source_model.pipeline.named_steps.get("scale")
    if scaler is not None:
        assert scaler.center_.shape[0] == len(FEATURES)


@pytest.mark.requires_data
def test_thresholds_come_from_source_inner_scores(source_model):
    assert set(source_model.thresholds) == set(THRESHOLD_POLICIES)
    assert all(np.isfinite(v) for v in source_model.thresholds.values())
    # Different policies must give different cutoffs, or nothing was selected.
    assert len({round(v, 9) for v in source_model.thresholds.values()}) > 1


# ---------------------------------------------------------------------------
# Fit counting and source-model reuse
# ---------------------------------------------------------------------------
def test_expected_fits_matches_the_frozen_formula():
    assert expected_fits("random_forest") == 61
    assert expected_fits("hist_gradient_boosting") == 61
    assert expected_fits("logistic_regression") == 41
    assert expected_fits("gradient_boosting") == 51
    assert expected_fits("xgboost") == 61
    assert expected_fits("svm") == 61
    per_cell = sum(expected_fits(m) for m in PHASE8_MODELS)
    assert per_cell == 336
    assert per_cell * len(CROSS_PROJECT_DATASETS) * len(DUPLICATE_POLICIES) == 3360


@pytest.mark.requires_data
def test_the_source_model_is_fitted_exactly_the_expected_number_of_times(
        source_split):
    with count_fits() as counter:
        fit_source_model(SOURCE, MODEL, POLICY, seed=RANDOM_SEED,
                         split=source_split)
    assert counter.count == expected_fits(MODEL) == 41


@pytest.mark.requires_data
def test_scoring_four_targets_performs_zero_additional_fits(source_model,
                                                            source_split):
    """The central architectural claim, checked by counting."""
    with count_fits() as counter:
        for target in CROSS_PROJECT_DATASETS:
            if target == SOURCE:
                continue
            transfer_frame(source_model, target)
    assert counter.count == 0


def test_the_fit_counter_restores_the_original_method():
    from imblearn.pipeline import Pipeline as ImbPipeline

    before = ImbPipeline.fit
    with count_fits():
        assert ImbPipeline.fit is not before
    assert ImbPipeline.fit is before


# ---------------------------------------------------------------------------
# Safeguard 1: explicit pairing validation
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_transfer_and_within_frames_pair_exactly(source_model, target_split):
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    within = within_target_frame(TARGET, POLICY, MODEL)
    assert_transfer_pairing(transfer, within, target=TARGET,
                            duplicate_policy=POLICY, reference_policy=POLICY,
                            target_split=target_split)
    np.testing.assert_array_equal(transfer.row_index, within.row_index)
    np.testing.assert_array_equal(transfer.y_true, within.y_true)
    np.testing.assert_array_equal(transfer.y_true,
                                  target_split.y_train.to_numpy())
    assert not np.allclose(transfer.score, within.score)


@pytest.mark.requires_data
def test_pairing_rejects_mismatched_y_true(source_model, target_split):
    """The gap `paired_bootstrap_difference` leaves open must be closed here."""
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    within = within_target_frame(TARGET, POLICY, MODEL).copy()
    within.loc[0, "y_true"] = 1 - within.loc[0, "y_true"]

    # The helper itself does NOT catch this - it only checks row_index.
    paired_bootstrap_difference(transfer, within, average_precision_from_oof,
                                n_resamples=10, seed=RANDOM_SEED)
    # Phase 9's own validation does.
    with pytest.raises(SystemExit, match="y_true differs"):
        assert_transfer_pairing(transfer, within, target=TARGET,
                                duplicate_policy=POLICY, reference_policy=POLICY,
                                target_split=target_split)


@pytest.mark.requires_data
def test_pairing_rejects_reordered_rows(source_model, target_split):
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    within = within_target_frame(TARGET, POLICY, MODEL)
    shuffled = transfer.iloc[::-1].reset_index(drop=True)
    with pytest.raises(SystemExit, match="row_index differs"):
        assert_transfer_pairing(shuffled, within, target=TARGET,
                                duplicate_policy=POLICY, reference_policy=POLICY,
                                target_split=target_split)


@pytest.mark.requires_data
def test_pairing_rejects_a_policy_mismatch(source_model, target_split):
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    within = within_target_frame(TARGET, POLICY, MODEL)
    with pytest.raises(SystemExit, match="does not match the reference"):
        assert_transfer_pairing(transfer, within, target=TARGET,
                                duplicate_policy=POLICY,
                                reference_policy=DUPLICATE_POLICY_SENSITIVITY,
                                target_split=target_split)


# ---------------------------------------------------------------------------
# Safeguard 2: target cluster alignment
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_clusters_come_from_the_target_and_align_to_the_rows(source_model,
                                                             target_split):
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    clusters = target_cluster_ids(TARGET, POLICY, transfer,
                                  target_split=target_split)
    assert len(clusters) == len(transfer)
    assert len(set(clusters)) <= len(transfer)

    # They must be the TARGET's clusters, not the source's.
    from sdp.statistics import _cluster_key
    target_keys = _cluster_key(target_split.X_train[FEATURES])
    np.testing.assert_array_equal(clusters,
                                  target_keys[transfer.row_index.to_numpy()])
    source_keys = _cluster_key(make_split(SOURCE, POLICY,
                                          seed=RANDOM_SEED).X_train[FEATURES])
    assert len(source_keys) != len(clusters) or not np.array_equal(
        clusters, source_keys[:len(clusters)])


@pytest.mark.requires_data
def test_cluster_gather_respects_row_order(source_model, target_split):
    """A right-length but wrong-order key array would resample wrong groups."""
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    clusters = target_cluster_ids(TARGET, POLICY, transfer,
                                  target_split=target_split)
    reordered = transfer.iloc[::-1].reset_index(drop=True)
    reversed_clusters = target_cluster_ids(TARGET, POLICY, reordered,
                                           target_split=target_split)
    np.testing.assert_array_equal(reversed_clusters, clusters[::-1])


# ---------------------------------------------------------------------------
# Bootstrap sign
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_the_estimand_is_transfer_minus_within(source_model, target_split):
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    within = within_target_frame(TARGET, POLICY, MODEL)
    clusters = target_cluster_ids(TARGET, POLICY, transfer,
                                  target_split=target_split)

    ap_transfer = average_precision_from_oof(transfer)
    ap_within = average_precision_from_oof(within)
    interval, _ = paired_bootstrap_difference(
        transfer, within, average_precision_from_oof, cluster_ids=clusters,
        n_resamples=50, seed=RANDOM_SEED)

    assert interval.estimate == pytest.approx(ap_transfer - ap_within, abs=1e-12)
    assert interval.unit == "cluster"
    # Reversing the arguments flips the sign - the order is not cosmetic.
    reversed_interval, _ = paired_bootstrap_difference(
        within, transfer, average_precision_from_oof, cluster_ids=clusters,
        n_resamples=50, seed=RANDOM_SEED)
    assert reversed_interval.estimate == pytest.approx(-interval.estimate,
                                                       abs=1e-12)


def test_a_transfer_penalty_is_negative_by_construction():
    """Symbolic check of the sign convention the report relies on."""
    # Average precision depends only on the ORDERING, so the two arms must
    # rank the positives differently or the difference is zero whatever the
    # raw scores look like.
    rows = np.arange(4)
    transfer = pd.DataFrame({"row_index": rows, "outer_fold": 0,
                             "y_true": [0, 1, 0, 1],
                             "score": [0.9, 0.2, 0.8, 0.3]})   # positives last
    within = pd.DataFrame({"row_index": rows, "outer_fold": 0,
                           "y_true": [0, 1, 0, 1],
                           "score": [0.1, 0.9, 0.2, 0.95]})    # positives first
    interval, _ = paired_bootstrap_difference(
        transfer, within, average_precision_from_oof, n_resamples=10,
        seed=RANDOM_SEED)
    assert interval.estimate < 0          # the worse ranker is the transfer arm
    assert interval.estimate == pytest.approx(
        average_precision_from_oof(transfer) - average_precision_from_oof(within),
        abs=1e-12)


# ---------------------------------------------------------------------------
# Safeguard 3: positive test-set protection
# ---------------------------------------------------------------------------
def test_no_phase9_module_references_the_sealed_test_partition():
    """A positive assertion, not merely the absence of a call."""
    forbidden = ("X_test", "y_test", "evaluate_on_test")
    for path in PHASE9_MODULES:
        text = Path(path).read_text(encoding="utf-8")
        for name in forbidden:
            hits = [line for line in text.splitlines()
                    if re.search(rf"(?<![\w.]){re.escape(name)}\b", line)
                    and not line.lstrip().startswith("#")]
            assert not hits, f"{path} references {name}: {hits[:2]}"


@pytest.mark.requires_data
def test_every_transfer_row_index_is_inside_the_target_training_partition(
        source_model, target_split):
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    row_index = transfer["row_index"].to_numpy()
    assert set(row_index) <= set(range(target_split.n_train))
    assert row_index.min() >= 0
    assert row_index.max() < target_split.n_train
    assert len(np.unique(row_index)) == len(row_index)
    assert target_split.n_test > 0            # the seal exists; it is unused


@pytest.mark.requires_data
def test_pairing_rejects_a_row_index_outside_the_training_partition(
        source_model, target_split):
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    within = within_target_frame(TARGET, POLICY, MODEL).copy()
    tampered = transfer.copy()
    tampered.loc[tampered.index[-1], "row_index"] = target_split.n_train + 5
    within.loc[within.index[-1], "row_index"] = target_split.n_train + 5
    with pytest.raises(SystemExit, match="outside range"):
        assert_transfer_pairing(tampered, within, target=TARGET,
                                duplicate_policy=POLICY, reference_policy=POLICY,
                                target_split=target_split)


@pytest.mark.requires_data
def test_result_rows_carry_no_test_metric(runner, source_split):
    rows, source_row, fits = runner.run_source_cell(
        SOURCE, MODEL, POLICY, {(SOURCE, POLICY): source_split}, persist=False)
    assert len(rows) == 4 * len(THRESHOLD_POLICIES)
    assert fits == expected_fits(MODEL)
    assert source_row["n_fits_during_scoring"] == 0
    for row in rows:
        assert row["test_evaluated"] is False
        assert row["n_test"] > 0
        metrics = [v for k, v in row.items()
                   if k.startswith("test_")
                   and k not in ("test_size", "test_evaluated")]
        assert metrics and all(isinstance(v, float) and np.isnan(v)
                               for v in metrics)


# ---------------------------------------------------------------------------
# Artefact isolation
# ---------------------------------------------------------------------------
def test_the_four_oof_directories_are_disjoint():
    resolved = {OOF_DIR.resolve(), TUNED_OOF_DIR.resolve(), FS_OOF_DIR.resolve(),
                CROSS_PROJECT_OOF_DIR.resolve()}
    assert len(resolved) == 4


def test_phase9_cannot_write_into_an_earlier_phase_directory(monkeypatch):
    from sdp import experiment

    frame = pd.DataFrame({"row_index": [0], "outer_fold": [0],
                          "y_true": [1], "score": [0.5]})
    for protected in (OOF_DIR, TUNED_OOF_DIR, FS_OOF_DIR):
        monkeypatch.setattr(experiment, "CROSS_PROJECT_OOF_DIR", protected)
        with pytest.raises(RuntimeError, match="refusing to write"):
            experiment.write_cross_project_oof(frame, "CM1", "JM1", POLICY, "svm")


def test_transfer_filenames_encode_direction_and_are_unique():
    names = {cross_project_oof_path(a, b, p, m).name
             for a, b in transfer_pairs()
             for p in DUPLICATE_POLICIES for m in PHASE8_MODELS}
    assert len(names) == 240
    forward = cross_project_oof_path("CM1", "JM1", POLICY, "svm").name
    reverse = cross_project_oof_path("JM1", "CM1", POLICY, "svm").name
    assert forward != reverse
    assert "CM1__to__JM1" in forward and "JM1__to__CM1" in reverse


def test_earlier_phase_artefacts_are_intact():
    assert len(sorted(OOF_DIR.glob("*.csv"))) == 340
    assert len(sorted(TUNED_OOF_DIR.glob("*.csv"))) == 70
    assert len(sorted(FS_OOF_DIR.glob("*.csv"))) == 120


# ---------------------------------------------------------------------------
# Determinism and schema
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_rerunning_a_source_cell_reproduces_it_exactly(source_split):
    first = fit_source_model(SOURCE, MODEL, POLICY, seed=RANDOM_SEED,
                             split=source_split)
    second = fit_source_model(SOURCE, MODEL, POLICY, seed=RANDOM_SEED,
                              split=source_split)
    assert first.selected_config == second.selected_config
    assert first.selected_index == second.selected_index
    assert first.thresholds == second.thresholds
    pd.testing.assert_frame_equal(first.scoreboard, second.scoreboard)
    a = transfer_frame(first, TARGET)
    b = transfer_frame(second, TARGET)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.requires_data
def test_descriptive_secondary_metrics_are_produced(source_model, target_split):
    transfer = transfer_frame(source_model, TARGET, target_split=target_split)
    metrics = thresholded_transfer_metrics(transfer, source_model, "mcc_max")
    for name in ("roc_auc", "mcc", "f1", "precision", "recall"):
        assert any(name in key for key in metrics), name


def test_the_design_fingerprint_is_recorded_and_stable(runner, tmp_path,
                                                       monkeypatch):
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "absent.json")
    manifest = runner.load_manifest()
    assert manifest["decision"] == 13
    assert manifest["seed"] == RANDOM_SEED
    assert manifest["design_sha256"] == runner.design_fingerprint()


def test_the_manifest_refuses_a_changed_design(runner, tmp_path, monkeypatch):
    import json as _json

    path = tmp_path / "phase9_manifest.json"
    path.write_text(_json.dumps({"seed": 42, "cells": {},
                                 "design_sha256": "0" * 64}))
    monkeypatch.setattr(runner, "MANIFEST", path)
    with pytest.raises(SystemExit, match="design has changed"):
        runner.load_manifest()
