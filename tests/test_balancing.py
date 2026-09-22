"""Phase 6 tests: Decision 10 balancing, leakage, checkpointing and the audit.

Written before the full grid runs. The guarantees these pin down:

* balancing touches training rows only, in the inner and the outer loop alike;
* the three class_weight mechanisms are actually applied, not silently skipped;
* SMOTE's infeasible output is measured and never repaired;
* an interrupted run resumes without recomputing or corrupting completed cells.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sdp.config import RANDOM_SEED, TARGET_COLUMN
from sdp.datasets import CANONICAL_FEATURES, verify_manifest
from sdp.experiment import run_configuration_nested, validate_results_frame
from sdp.models import (
    CLASS_WEIGHT_MECHANISM,
    CW_PARAM,
    CW_SAMPLE,
    CW_SCALE_POS,
    MODEL_ORDER,
    build_estimator,
    build_pipeline,
    build_resampler,
    class_weight_fit_params,
    smote_k_neighbors,
)
from sdp.policy import (
    BALANCING_CLASS_WEIGHT,
    BALANCING_EXCLUDED,
    BALANCING_NONE,
    BALANCING_RANDOM_OVERSAMPLE,
    BALANCING_SMOTE,
    BALANCING_STRATEGIES,
    CLASS_WEIGHT_NOT_APPLICABLE,
    DECISIONS,
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
    BalancingError,
    class_weight_applicable,
    validate_balancing,
)
from sdp.smote_audit import audit_synthetic, split_synthetic
from sdp.splits import make_cv, make_split

FEATURES = list(CANONICAL_FEATURES)


def imbalanced(n: int = 300, positive: int = 30) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(RANDOM_SEED)
    X = pd.DataFrame(rng.random((n, len(FEATURES))) * 10 + 1, columns=FEATURES)
    y = pd.Series([1] * positive + [0] * (n - positive), name=TARGET_COLUMN)
    return X, y


# ---------------------------------------------------------------------------
# Decision 10 as frozen
# ---------------------------------------------------------------------------
def test_decision_10_is_frozen() -> None:
    """Decision 10 stays where it is as later phases append their own.

    This asserts Decision 10's position and content, not the total number of
    decisions - Phase 7 added Decision 11, and a count assertion here would
    make every future phase look like a Phase 6 regression.
    """
    assert DECISIONS[9].number == 10
    assert DECISIONS[9].title == "Class-imbalance handling"
    assert len(DECISIONS) >= 10


def test_balancing_set_is_closed_at_four() -> None:
    assert BALANCING_STRATEGIES == (
        "none", "class_weight", "random_oversample", "smote")


def test_undersampling_is_excluded_with_a_recorded_reason() -> None:
    assert "random_undersample" in BALANCING_EXCLUDED
    with pytest.raises(BalancingError, match="Decision 10 excludes"):
        validate_balancing("random_undersample")


def test_class_weight_is_not_applicable_for_exactly_two_models() -> None:
    assert CLASS_WEIGHT_NOT_APPLICABLE == ("knn", "majority")
    not_applicable = [m for m in MODEL_ORDER if not class_weight_applicable(m)]
    assert len(not_applicable) == 2
    # 2 models x 5 datasets x 2 policies = the 20 not_applicable cells
    assert len(not_applicable) * 5 * 2 == 20


def test_inapplicable_class_weight_raises_rather_than_falling_back() -> None:
    """Decision 10 forbids silently substituting `none`."""
    for model in CLASS_WEIGHT_NOT_APPLICABLE:
        with pytest.raises(Exception, match="not applicable"):
            build_estimator(model, balancing=BALANCING_CLASS_WEIGHT,
                            y_train=np.array([0, 1]))


# ---------------------------------------------------------------------------
# The three class_weight mechanisms are really applied
# ---------------------------------------------------------------------------
def test_every_applicable_model_has_a_declared_mechanism() -> None:
    applicable = [m for m in MODEL_ORDER if class_weight_applicable(m)]
    assert len(applicable) == 7
    assert set(applicable) == set(CLASS_WEIGHT_MECHANISM)


def test_class_weight_param_mechanism_reaches_the_estimator() -> None:
    for model, mechanism in CLASS_WEIGHT_MECHANISM.items():
        if mechanism != CW_PARAM:
            continue
        estimator = build_estimator(model, balancing=BALANCING_CLASS_WEIGHT,
                                    y_train=np.array([0] * 90 + [1] * 10))
        assert estimator.get_params()["class_weight"] == "balanced", model
        plain = build_estimator(model, balancing=BALANCING_NONE)
        assert plain.get_params()["class_weight"] is None, model


def test_scale_pos_weight_is_the_training_fold_ratio() -> None:
    y = np.array([0] * 90 + [1] * 10)
    estimator = build_estimator("xgboost", balancing=BALANCING_CLASS_WEIGHT,
                                y_train=y)
    assert CLASS_WEIGHT_MECHANISM["xgboost"] == CW_SCALE_POS
    assert estimator.get_params()["scale_pos_weight"] == pytest.approx(9.0)


def test_sample_weight_mechanism_produces_balanced_weights() -> None:
    y = pd.Series([0] * 90 + [1] * 10)
    params = class_weight_fit_params("gradient_boosting",
                                     BALANCING_CLASS_WEIGHT, y)
    assert CLASS_WEIGHT_MECHANISM["gradient_boosting"] == CW_SAMPLE
    weights = params["model__sample_weight"]
    # Balanced weighting equalises total mass per class.
    assert weights[y == 1].sum() == pytest.approx(weights[y == 0].sum())
    assert class_weight_fit_params("random_forest", BALANCING_CLASS_WEIGHT, y) == {}
    assert class_weight_fit_params("gradient_boosting", BALANCING_NONE, y) == {}


def test_class_weight_actually_changes_the_fitted_model() -> None:
    """A weight that never reaches the estimator would be an invisible no-op."""
    X, y = imbalanced()
    plain = build_pipeline("logistic_regression", balancing=BALANCING_NONE,
                           y_train=y).fit(X, y)
    weighted = build_pipeline("logistic_regression",
                              balancing=BALANCING_CLASS_WEIGHT,
                              y_train=y).fit(X, y)
    assert not np.allclose(plain.named_steps["model"].coef_,
                           weighted.named_steps["model"].coef_)


# ---------------------------------------------------------------------------
# Resamplers
# ---------------------------------------------------------------------------
def test_only_resampling_strategies_insert_a_pipeline_step() -> None:
    X, y = imbalanced()
    for strategy in BALANCING_STRATEGIES:
        if strategy == BALANCING_CLASS_WEIGHT:
            continue
        steps = dict(build_pipeline("decision_tree", balancing=strategy,
                                    y_train=y).named_steps)
        expected = strategy in (BALANCING_RANDOM_OVERSAMPLE, BALANCING_SMOTE)
        assert ("balance" in steps) == expected, strategy
    assert build_resampler(BALANCING_NONE) is None
    assert build_resampler(BALANCING_CLASS_WEIGHT) is None


def test_random_oversampling_equalises_the_training_classes() -> None:
    X, y = imbalanced()
    _, y_res = build_resampler(BALANCING_RANDOM_OVERSAMPLE,
                               y_train=y).fit_resample(X, y)
    counts = pd.Series(y_res).value_counts()
    assert counts[0] == counts[1]


def test_smote_creates_new_points_rather_than_copies() -> None:
    X, y = imbalanced()
    X_res, y_res = build_resampler(BALANCING_SMOTE, y_train=y).fit_resample(X, y)
    synthetic = split_synthetic(X, pd.DataFrame(X_res, columns=FEATURES))
    assert len(synthetic) > 0
    # Oversampling duplicates; SMOTE interpolates, so most points are new.
    merged = synthetic.merge(X.drop_duplicates(), how="inner")
    assert len(merged) < len(synthetic) * 0.5


def test_smote_k_is_capped_to_the_minority_count() -> None:
    assert smote_k_neighbors(np.array([0] * 50 + [1] * 30)) == 5
    assert smote_k_neighbors(np.array([0] * 50 + [1] * 3)) == 2
    assert smote_k_neighbors(np.array([0] * 50 + [1] * 2)) == 1


def test_a_sampler_never_changes_the_number_of_predictions() -> None:
    """imblearn bypasses the sampler at predict time - the leakage guarantee."""
    X, y = imbalanced()
    for strategy in (BALANCING_RANDOM_OVERSAMPLE, BALANCING_SMOTE):
        pipeline = build_pipeline("decision_tree", balancing=strategy,
                                  y_train=y).fit(X, y)
        assert len(pipeline.predict(X)) == len(X), strategy
        assert len(pipeline.predict(X.iloc[:37])) == 37, strategy


# ---------------------------------------------------------------------------
# Leakage under balancing
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
@pytest.mark.parametrize("balancing", list(BALANCING_STRATEGIES))
def test_balanced_runs_never_unseal_the_test_set(balancing: str) -> None:
    records = run_configuration_nested("KC2", DUPLICATE_POLICY_PRIMARY,
                                       "decision_tree", balancing=balancing,
                                       persist_oof=False)
    assert len(records) == 5
    for record in records:
        assert record.test_evaluated is False
        assert record.balancing == balancing
        for name, value in record.metrics.items():
            if name.startswith("test_"):
                assert np.isnan(value), name


@pytest.mark.requires_data
def test_oof_covers_each_training_row_exactly_once_under_balancing() -> None:
    from sdp.experiment import nested_cross_validate

    split = make_split("KC2", DUPLICATE_POLICY_PRIMARY)
    for balancing in (BALANCING_CLASS_WEIGHT, BALANCING_SMOTE):
        _, oof, _, _, _, _ = nested_cross_validate(
            split, "decision_tree", balancing=balancing)
        assert len(oof) == split.n_train, balancing
        assert oof["row_index"].is_unique
        assert set(oof["row_index"]) == set(range(split.n_train))
        assert oof["outer_fold"].nunique() == 5
        # Balancing must not alter the held-out labels.
        np.testing.assert_array_equal(
            oof.sort_values("row_index")["y_true"].to_numpy(),
            split.y_train.to_numpy())


@pytest.mark.requires_data
def test_balancing_does_not_change_the_validation_fold_size() -> None:
    """Resampling a validation fold would change its row count; it must not."""
    split = make_split("KC2", DUPLICATE_POLICY_PRIMARY)
    X, y = split.X_train, split.y_train
    for train_index, validation_index in make_cv().split(X, y):
        pipeline = build_pipeline("decision_tree", balancing=BALANCING_SMOTE,
                                  y_train=y.iloc[train_index])
        pipeline.fit(X.iloc[train_index], y.iloc[train_index])
        assert len(pipeline.predict(X.iloc[validation_index])) == len(validation_index)


@pytest.mark.requires_data
def test_balanced_runs_leave_raw_data_untouched() -> None:
    run_configuration_nested("KC2", DUPLICATE_POLICY_PRIMARY, "decision_tree",
                             balancing=BALANCING_SMOTE, persist_oof=False)
    assert all(verify_manifest().values())


@pytest.mark.requires_data
def test_duplicate_policies_stay_isolated_under_balancing() -> None:
    primary = make_split("KC1", DUPLICATE_POLICY_PRIMARY)
    sensitivity = make_split("KC1", DUPLICATE_POLICY_SENSITIVITY)
    assert primary.n_train != sensitivity.n_train
    assert primary.duplicate_policy != sensitivity.duplicate_policy


@pytest.mark.requires_data
def test_balanced_runs_are_deterministic_under_seed_42() -> None:
    first = run_configuration_nested("KC2", DUPLICATE_POLICY_PRIMARY,
                                     "decision_tree", balancing=BALANCING_SMOTE,
                                     persist_oof=False)
    second = run_configuration_nested("KC2", DUPLICATE_POLICY_PRIMARY,
                                      "decision_tree", balancing=BALANCING_SMOTE,
                                      persist_oof=False)
    for a, b in zip(first, second, strict=True):
        assert a.threshold_value_mean == pytest.approx(b.threshold_value_mean)
        for key, value in a.metrics.items():
            other = b.metrics[key]
            if isinstance(value, float) and np.isnan(value):
                assert np.isnan(other), key
            else:
                assert value == pytest.approx(other), key


@pytest.mark.requires_data
def test_threshold_selection_remains_nested_after_balancing() -> None:
    """Corrupting the outer validation labels must not move the thresholds."""
    from sdp.experiment import nested_cross_validate

    split = make_split("KC2", DUPLICATE_POLICY_PRIMARY)
    _, _, before, _, _, _ = nested_cross_validate(
        split, "logistic_regression", balancing=BALANCING_CLASS_WEIGHT)
    poisoned = type(split)(
        dataset=split.dataset, duplicate_policy=split.duplicate_policy,
        seed=split.seed, X_train=split.X_train, X_test=split.X_test,
        y_train=split.y_train, y_test=1 - split.y_test,
        contamination=split.contamination)
    _, _, after, _, _, _ = nested_cross_validate(
        poisoned, "logistic_regression", balancing=BALANCING_CLASS_WEIGHT)
    for policy in before:
        assert before[policy] == after[policy], policy


@pytest.mark.requires_data
def test_phase5_results_are_unaffected_by_the_phase6_changes() -> None:
    """`none` must still reproduce the stored Phase 5 numbers exactly."""
    from sdp.config import MODEL_RESULTS_CSV

    if not MODEL_RESULTS_CSV.is_file():
        pytest.skip("Phase 5 results not present")
    stored = pd.read_csv(MODEL_RESULTS_CSV)
    row = stored[(stored.dataset == "KC2")
                 & (stored.duplicate_policy == DUPLICATE_POLICY_PRIMARY)
                 & (stored.model == "decision_tree")
                 & (stored.threshold_policy == "fixed_0.5")].iloc[0]

    records = run_configuration_nested("KC2", DUPLICATE_POLICY_PRIMARY,
                                       "decision_tree", balancing=BALANCING_NONE,
                                       persist_oof=False)
    fixed = [r for r in records if r.threshold_policy == "fixed_0.5"][0]
    assert fixed.metrics["cv_average_precision_mean"] == pytest.approx(
        float(row["cv_average_precision_mean"]))
    assert fixed.metrics["cv_roc_auc_mean"] == pytest.approx(
        float(row["cv_roc_auc_mean"]))


# ---------------------------------------------------------------------------
# SMOTE feasibility audit
# ---------------------------------------------------------------------------
def test_audit_detects_impossible_synthetic_observations() -> None:
    real = pd.DataFrame([dict.fromkeys(FEATURES, 4.0)])
    real.loc[0, ["n", "total_Op", "total_Opnd"]] = [8.0, 4.0, 4.0]
    bad = pd.DataFrame([dict.fromkeys(FEATURES, 4.0)])
    bad.loc[0, ["n", "total_Op", "total_Opnd"]] = [99.0, 4.0, 4.0]   # identity broken
    bad.loc[0, "lOCode"] = 4.5                                        # fractional
    bad.loc[0, "v(g)"] = 0.5                                          # below 1

    result = audit_synthetic(real, bad)
    assert result["synth_halstead_length_identity"] == 1
    assert result["synth_cyclomatic_lt_1"] == 1
    assert result["synth_fractional_strict_integer"] == 1
    assert result["synth_any_group_a"] == 1
    assert result["synth_any_group_a_rate"] == 1.0


def test_audit_reports_the_real_baseline_not_just_the_synthetic_rate() -> None:
    """Judging synthetic points against zero would blame SMOTE for source data."""
    real = pd.DataFrame([dict.fromkeys(FEATURES, 4.0)])
    real.loc[0, ["n", "total_Op", "total_Opnd"]] = [99.0, 4.0, 4.0]
    clean = pd.DataFrame([dict.fromkeys(FEATURES, 4.0)])
    clean.loc[0, ["n", "total_Op", "total_Opnd"]] = [8.0, 4.0, 4.0]

    result = audit_synthetic(real, clean)
    assert result["real_any_group_a_rate"] == 1.0
    assert result["synth_any_group_a_rate"] == 0.0


def test_audit_never_modifies_the_synthetic_observations() -> None:
    """Decision 10 forbids clipping, rounding, repair or discarding."""
    real = pd.DataFrame([dict.fromkeys(FEATURES, 4.0)])
    synthetic = pd.DataFrame([dict.fromkeys(FEATURES, 4.5)])
    before = synthetic.copy(deep=True)
    audit_synthetic(real, synthetic)
    pd.testing.assert_frame_equal(synthetic, before)


def test_audit_flags_values_outside_the_training_range() -> None:
    real = pd.DataFrame([dict.fromkeys(FEATURES, 4.0),
                         dict.fromkeys(FEATURES, 6.0)])
    outside = pd.DataFrame([dict.fromkeys(FEATURES, 100.0)])
    assert audit_synthetic(real, outside)["synth_outside_train_range"] == 1


@pytest.mark.requires_data
def test_real_smote_output_is_audited_fold_locally() -> None:
    split = make_split("KC2", DUPLICATE_POLICY_PRIMARY)
    X, y = split.X_train, split.y_train
    train_index, _ = next(iter(make_cv().split(X, y)))
    X_fit, y_fit = X.iloc[train_index], y.iloc[train_index]

    X_res, _ = build_resampler(BALANCING_SMOTE, y_train=y_fit).fit_resample(X_fit, y_fit)
    synthetic = split_synthetic(X_fit, pd.DataFrame(X_res, columns=FEATURES))
    result = audit_synthetic(X_fit, synthetic)

    assert result["n_synthetic"] > 0
    assert result["n_real_train"] == len(X_fit)
    # SMOTE interpolates within the convex hull, so nothing should escape it.
    assert result["synth_outside_train_range"] == 0
    # Fractional line counts are the dominant artefact on count-valued metrics.
    assert result["synth_fractional_strict_integer"] > 0
    assert result["real_fractional_strict_integer"] == 0


# ---------------------------------------------------------------------------
# Checkpointing, resume and the manifest
# ---------------------------------------------------------------------------
def test_grid_definition_matches_decision_10() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "runner", "scripts/06_run_balancing_experiments.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    grid = runner.build_grid()
    assert len(grid) == 360
    assert len({(d, p) for d, p, _, _ in grid}) == 10
    not_applicable = [c for c in grid
                      if c[3] == BALANCING_CLASS_WEIGHT
                      and not class_weight_applicable(c[2])]
    assert len(not_applicable) == 20
    assert len(grid) - len(not_applicable) == 340


def test_cell_validation_rejects_incomplete_or_unsealed_artefacts() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "runner", "scripts/06_run_balancing_experiments.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    good = [{"status": "ok", "test_evaluated": False,
             "cv_average_precision_mean": 0.5} for _ in range(5)]
    assert runner.validate_cell_rows(good)

    assert not runner.validate_cell_rows(good[:3])          # wrong row count
    unsealed = [dict(r) for r in good]
    unsealed[0]["test_evaluated"] = True
    assert not runner.validate_cell_rows(unsealed)          # test set unsealed
    missing = [dict(r) for r in good]
    missing[0]["cv_average_precision_mean"] = float("nan")
    assert not runner.validate_cell_rows(missing)           # metric missing

    not_applicable = [{"status": "not_applicable", "test_evaluated": False,
                       "cv_average_precision_mean": float("nan")}
                      for _ in range(5)]
    assert runner.validate_cell_rows(not_applicable)


@pytest.mark.requires_data
def test_manifest_records_every_completed_cell(tmp_path) -> None:
    """A manifest entry is the record that a cell finished and passed validation."""
    from sdp.config import RESULTS_DIR

    manifest_path = RESULTS_DIR / "phase6_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("run scripts/06_run_balancing_experiments.py --preflight first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["seed"] == RANDOM_SEED
    for key, value in manifest["cells"].items():
        assert value["status"] in ("ok", "not_applicable", "failed")
        assert len(key.split("|")) == 4
        if value["status"] != "failed":
            assert value["rows"] == 5


# ---------------------------------------------------------------------------
# OOF artefact isolation between phases and strategies
# ---------------------------------------------------------------------------
def test_oof_paths_are_distinct_per_balancing_strategy() -> None:
    """Regression test for a defect preflight caught.

    oof_path() originally keyed on (dataset, policy, model) alone, so a Phase 6
    run overwrote the Phase 5 artefact for the same cell, and each balancing
    strategy overwrote the previous one. That would have corrupted Phase 5's
    evidence and made Phase 6's paired comparisons impossible.
    """
    from sdp.experiment import oof_path

    paths = {b: oof_path("KC2", DUPLICATE_POLICY_PRIMARY, "logistic_regression", b)
             for b in BALANCING_STRATEGIES}
    assert len(set(paths.values())) == len(BALANCING_STRATEGIES)

    # `none` keeps the Phase 5 filename, so those 90 artefacts stay valid.
    assert paths[BALANCING_NONE].name == \
        "KC2__primary_all_rows__logistic_regression.csv"
    for strategy in BALANCING_STRATEGIES:
        if strategy != BALANCING_NONE:
            assert strategy in paths[strategy].name


@pytest.mark.requires_data
def test_a_balanced_run_does_not_touch_the_phase5_artefact(tmp_path, monkeypatch) -> None:
    """A balanced run must write beside the Phase 5 artefact, never over it.

    The whole test runs inside a redirected OOF directory. An earlier version
    wrote into the real one and deleted the file afterwards to tidy up - which
    silently destroyed a genuine Phase 6 grid artefact every time the suite ran.
    A test that has to clean up inside a results directory is a test pointed at
    the wrong directory.
    """
    from sdp import experiment
    from sdp.datasets import sha256_of
    from sdp.experiment import oof_path

    real_phase5 = oof_path("KC2", DUPLICATE_POLICY_PRIMARY, "decision_tree")
    if not real_phase5.is_file():
        pytest.skip("Phase 5 OOF artefact not present")

    # oof_path reads this module global at call time, so redirecting it sends
    # both the run and the assertions into the sandbox.
    monkeypatch.setattr(experiment, "OOF_DIR", tmp_path)
    sandboxed = oof_path("KC2", DUPLICATE_POLICY_PRIMARY, "decision_tree")
    assert sandboxed.parent == tmp_path, "the redirect did not take effect"
    sandboxed.write_bytes(real_phase5.read_bytes())

    before = sha256_of(sandboxed)
    run_configuration_nested("KC2", DUPLICATE_POLICY_PRIMARY, "decision_tree",
                             balancing=BALANCING_SMOTE, persist_oof=True)

    assert sha256_of(sandboxed) == before, "a Phase 6 run overwrote a Phase 5 artefact"
    written = oof_path("KC2", DUPLICATE_POLICY_PRIMARY, "decision_tree",
                       BALANCING_SMOTE)
    assert written.is_file()
    assert written != sandboxed


@pytest.mark.requires_data
def test_the_suite_never_writes_into_the_real_oof_directory() -> None:
    """The 340 grid artefacts are evidence, and no test may modify them.

    This pins the count so that a future test which persists out-of-fold
    predictions without redirecting the directory fails here rather than
    quietly corrupting the substrate every Phase 6 statistic is computed from.
    """
    from sdp.experiment import OOF_DIR

    if not OOF_DIR.is_dir():
        pytest.skip("no OOF directory")
    present = sorted(p.name for p in OOF_DIR.glob("*.csv"))
    assert len(present) == 340, (
        f"expected the 340 Phase 6 artefacts, found {len(present)}; "
        "a test or script has written into or deleted from experiments/oof/")
