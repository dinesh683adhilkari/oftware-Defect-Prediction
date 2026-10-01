"""Phase 11 integrity tests (Decision 15).

These guard the one thing Phase 11 exists to protect: that the global model
family is chosen from pooled training-partition out-of-fold average precision
and nothing else, that the final hyperparameters and thresholds come from
training data alone, and that the sealed test partitions are unreachable until
all of that has happened.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sdp.config import RANDOM_SEED
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import tuned_oof_path
from sdp.final_model import (
    FinalModel,
    SealedTestGate,
    assert_complete_oof,
    assert_selection_evidence_is_clean,
    evaluate_on_sealed_test,
    fit_final_model,
    load_family_oof,
    open_sealed_test_gate,
    select_global_family,
)
from sdp.policy import (
    DECISIONS,
    FORBIDDEN_SELECTION_EVIDENCE,
    GLOBAL_SELECTION_METRIC,
    GLOBAL_SELECTION_ORDER,
    GLOBAL_SELECTION_POOLED_ROWS,
    PHASE11_BALANCING,
    PHASE11_DATASETS,
    PHASE11_DUPLICATE_POLICY,
    PHASE11_FEATURE_CONFIG,
    PHASE11_INNER_RANDOM_STATE,
    PHASE11_SELECTION_EVENTS,
    PHASE11_TEST_EVALUATION_EVENTS,
    PHASE11_THRESHOLD_PRIMARY,
    PHASE11_THRESHOLD_REPORTED,
    FinalSelectionError,
    SealedTestError,
    break_selection_tie,
    decision15_design_fingerprint,
    phase10_design_fingerprint,
    validate_selection_candidate,
)
from sdp.splits import make_split

FEATURES = list(CANONICAL_FEATURES)
CHEAP_DATASET, CHEAP_MODEL = "CM1", "logistic_regression"


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return _load("scripts/11_select_and_evaluate_final.py", "phase11_runner")


def _selection_table(values: dict[str, float]) -> pd.DataFrame:
    """A synthetic selection table, for exercising the selection rule."""
    return pd.DataFrame([
        {"model": m, "pooled_oof_average_precision": values[m],
         "n_pooled_observations": GLOBAL_SELECTION_POOLED_ROWS}
        for m in GLOBAL_SELECTION_ORDER])


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
def test_decision_15_exists_and_is_last():
    assert len(DECISIONS) == 15
    assert DECISIONS[14].number == 15
    assert DECISIONS[14].title == "Global final model selection and final evaluation"


def test_the_frozen_scope():
    assert tuple(PHASE11_DATASETS) == ("CM1", "JM1", "KC1", "KC2", "PC1")
    assert GLOBAL_SELECTION_ORDER == (
        "gradient_boosting", "hist_gradient_boosting", "logistic_regression",
        "random_forest", "svm", "xgboost")
    assert len(GLOBAL_SELECTION_ORDER) == 6
    assert PHASE11_DUPLICATE_POLICY == "primary_all_rows"
    assert PHASE11_FEATURE_CONFIG == "all_21_features"
    assert PHASE11_BALANCING == "none"
    assert len(CANONICAL_FEATURES) == 21
    assert PHASE11_INNER_RANDOM_STATE == 43
    assert RANDOM_SEED == 42


def test_exploratory_and_non_confirmatory_arms_are_excluded():
    for excluded in ("hist_gradient_boosting__smote", "knn", "decision_tree",
                     "majority", "mi_top_10", "mi_top_15"):
        assert excluded not in GLOBAL_SELECTION_ORDER
        with pytest.raises(FinalSelectionError):
            validate_selection_candidate(excluded)


def test_the_selection_metric_is_pooled_oof_average_precision():
    assert GLOBAL_SELECTION_METRIC == "pooled_oof_average_precision"
    assert PHASE11_THRESHOLD_PRIMARY == "mcc_max"
    assert "accuracy" not in PHASE11_THRESHOLD_REPORTED
    assert set(PHASE11_THRESHOLD_REPORTED) == {
        "mcc_max", "f1_max", "budget_top10", "budget_top20"}


def test_one_selection_event_and_five_evaluation_events():
    assert PHASE11_SELECTION_EVENTS == 1
    assert PHASE11_TEST_EVALUATION_EVENTS == 5 == len(PHASE11_DATASETS)


def test_the_decision_15_fingerprint_is_deterministic_and_distinct():
    first = decision15_design_fingerprint()
    assert first == decision15_design_fingerprint()
    assert len(first) == 64
    assert first != phase10_design_fingerprint()


def test_the_fingerprint_moves_when_a_frozen_parameter_moves(monkeypatch):
    from sdp import policy

    before = decision15_design_fingerprint()
    monkeypatch.setattr(policy, "GLOBAL_SELECTION_METRIC", "mean_of_dataset_ap")
    assert policy.decision15_design_fingerprint() != before
    monkeypatch.undo()
    monkeypatch.setattr(policy, "PHASE11_DUPLICATE_POLICY",
                        "sensitivity_exact_dedup")
    assert policy.decision15_design_fingerprint() != before


def test_the_phase7_search_space_fingerprint_is_unchanged(runner):
    assert runner.phase7_search_space_fingerprint().startswith("00f3574d994d40ea")


# ---------------------------------------------------------------------------
# Selection rule
# ---------------------------------------------------------------------------
def test_the_highest_pooled_ap_wins():
    values = {m: 0.30 for m in GLOBAL_SELECTION_ORDER}
    values["xgboost"] = 0.42
    selected, evidence = select_global_family(_selection_table(values))
    assert selected == "xgboost"
    assert evidence["pooled_oof_average_precision"] == pytest.approx(0.42)
    assert evidence["n_tied_candidates"] == 1
    assert evidence["selection_unit"] == "global_model_family"


def test_an_exact_tie_breaks_to_the_earlier_canonical_candidate():
    values = {m: 0.10 for m in GLOBAL_SELECTION_ORDER}
    values["svm"] = values["random_forest"] = 0.50
    selected, evidence = select_global_family(_selection_table(values))
    assert selected == "random_forest"          # earlier than svm
    assert evidence["n_tied_candidates"] == 2
    assert evidence["tie_rule"] == "earliest_in_canonical_order"


def test_a_near_tie_is_not_a_tie():
    """No tolerance is invented: a real difference decides, however small."""
    values = {m: 0.10 for m in GLOBAL_SELECTION_ORDER}
    values["random_forest"] = 0.50
    values["svm"] = 0.50 + 1e-12
    selected, evidence = select_global_family(_selection_table(values))
    assert selected == "svm"
    assert evidence["n_tied_candidates"] == 1


def test_the_tie_rule_follows_the_canonical_order():
    assert break_selection_tie(["svm", "gradient_boosting"]) == "gradient_boosting"
    assert break_selection_tie(["xgboost", "logistic_regression"]) == \
        "logistic_regression"
    assert break_selection_tie(["svm"]) == "svm"
    with pytest.raises(FinalSelectionError):
        break_selection_tie([])


def test_the_selection_table_must_hold_exactly_the_six_families():
    partial = _selection_table({m: 0.3 for m in GLOBAL_SELECTION_ORDER}).head(4)
    with pytest.raises(FinalSelectionError, match="exactly"):
        select_global_family(partial)


def test_dataset_ap_columns_are_labelled_descriptive():
    """Averaging the five dataset APs is forbidden; the naming says so."""
    from sdp.final_model import global_selection_table
    import inspect

    source = inspect.getsource(global_selection_table)
    assert "descriptive_oof_ap_" in source

    # Strip the docstring before inspecting: prose legitimately discusses
    # averaging in order to forbid it, and a substring check on "mean" would
    # flag the explanation rather than the behaviour.
    select_source = inspect.getsource(select_global_family)
    body = select_source.split('"""')[-1]
    assert "descriptive" not in body, (
        "the selection function must not read a descriptive column")
    for averaging in (".mean(", "np.mean", "np.average", "statistics.mean"):
        assert averaging not in body, (
            f"the selection function must not average anything; found "
            f"{averaging}")
    assert "pooled_oof_average_precision" in body


# ---------------------------------------------------------------------------
# Forbidden evidence
# ---------------------------------------------------------------------------
def test_selection_evidence_rejects_forbidden_columns():
    clean = ["model", "pooled_oof_average_precision", "n_pooled_observations",
             "descriptive_oof_ap_CM1"]
    assert_selection_evidence_is_clean(clean)
    for forbidden in ("test_average_precision", "roc_auc", "mcc", "f1",
                      "shap_importance", "transfer_delta_ap",
                      "feature_selection_delta", "threshold_mcc_max",
                      "accuracy"):
        with pytest.raises(FinalSelectionError, match="must not contain"):
            assert_selection_evidence_is_clean(clean + [forbidden])


def test_the_forbidden_evidence_list_covers_every_named_prohibition():
    for fragment in ("roc_auc", "mcc", "f1", "accuracy", "threshold", "shap",
                     "transfer", "feature_selection", "test_"):
        assert fragment in FORBIDDEN_SELECTION_EVIDENCE


def test_no_phase11_module_reads_another_phases_results():
    """Selection must not consume Phase 8, 9 or 10 evidence."""
    for path in ("src/sdp/final_model.py",
                 "scripts/11_select_and_evaluate_final.py"):
        text = Path(path).read_text(encoding="utf-8")
        for forbidden in ("read_fs_oof", "read_cross_project_oof",
                          "read_artefact", "phase8_", "phase9_", "phase10_"):
            hits = [line for line in text.splitlines()
                    if forbidden in line and not line.lstrip().startswith("#")]
            assert not hits, f"{path} consumes {forbidden}: {hits[:1]}"


# ---------------------------------------------------------------------------
# Out-of-fold completeness
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_every_training_row_has_exactly_one_oof_prediction():
    for dataset in PHASE11_DATASETS:
        split = make_split(dataset, PHASE11_DUPLICATE_POLICY, seed=RANDOM_SEED)
        for model in GLOBAL_SELECTION_ORDER:
            assert tuned_oof_path(dataset, PHASE11_DUPLICATE_POLICY, model,
                                  PHASE11_BALANCING).is_file()
    pooled = load_family_oof(CHEAP_MODEL)
    assert len(pooled) == GLOBAL_SELECTION_POOLED_ROWS == 12103
    assert set(pooled["dataset"]) == set(PHASE11_DATASETS)
    assert len(pooled["row_index"].unique()) == len(pooled)


def test_incomplete_oof_is_rejected():
    class FakeSplit:
        n_train = 4
        y_train = pd.Series([0, 1, 0, 1])

    good = pd.DataFrame({"row_index": [0, 1, 2, 3], "outer_fold": 0,
                         "y_true": [0, 1, 0, 1], "score": [.1, .9, .2, .8]})
    assert_complete_oof(good, FakeSplit())

    with pytest.raises(FinalSelectionError, match="rows for"):
        assert_complete_oof(good.head(3), FakeSplit())
    duplicated = good.copy()
    duplicated.loc[3, "row_index"] = 2
    with pytest.raises(FinalSelectionError, match="exactly once"):
        assert_complete_oof(duplicated, FakeSplit())
    relabelled = good.copy()
    relabelled.loc[0, "y_true"] = 1
    with pytest.raises(FinalSelectionError, match="labels"):
        assert_complete_oof(relabelled, FakeSplit())


# ---------------------------------------------------------------------------
# The sealed-test gate
# ---------------------------------------------------------------------------
def _fake_final(dataset: str, model: str = "random_forest",
                threshold: float = 0.4) -> FinalModel:
    return FinalModel(
        dataset=dataset, model=model,
        duplicate_policy=PHASE11_DUPLICATE_POLICY, pipeline=object(),
        selected_config={"n_estimators": 300},
        thresholds={p: threshold for p in PHASE11_THRESHOLD_REPORTED},
        n_train=100, n_defective_train=10, inner_ap_mean=0.4, n_candidates=12)


def test_the_gate_opens_only_when_every_dataset_is_fitted():
    complete = {d: _fake_final(d) for d in PHASE11_DATASETS}
    gate = open_sealed_test_gate("random_forest", complete)
    assert isinstance(gate, SealedTestGate)
    assert gate.selected_model == "random_forest"
    assert gate.datasets == tuple(PHASE11_DATASETS)
    assert gate.design_sha256 == decision15_design_fingerprint()


def test_the_gate_refuses_when_a_dataset_is_missing():
    partial = {d: _fake_final(d) for d in list(PHASE11_DATASETS)[:3]}
    with pytest.raises(SealedTestError, match="no final model"):
        open_sealed_test_gate("random_forest", partial)


def test_the_gate_refuses_a_family_other_than_the_selected_one():
    mixed = {d: _fake_final(d) for d in PHASE11_DATASETS}
    mixed["KC2"] = _fake_final("KC2", model="svm")
    with pytest.raises(SealedTestError, match="only the selected"):
        open_sealed_test_gate("random_forest", mixed)


def test_the_gate_refuses_without_a_fitted_threshold():
    models = {d: _fake_final(d) for d in PHASE11_DATASETS}
    models["CM1"].thresholds.pop(PHASE11_THRESHOLD_PRIMARY)
    with pytest.raises(SealedTestError, match="no mcc_max threshold"):
        open_sealed_test_gate("random_forest", models)
    models = {d: _fake_final(d) for d in PHASE11_DATASETS}
    models["CM1"].thresholds[PHASE11_THRESHOLD_PRIMARY] = float("nan")
    with pytest.raises(SealedTestError, match="non-finite"):
        open_sealed_test_gate("random_forest", models)


def test_the_sealed_test_cannot_be_reached_without_a_gate():
    final = _fake_final("CM1")
    for impostor in (None, "gate", {"selected_model": "random_forest"}, 42):
        with pytest.raises(SealedTestError, match="SealedTestGate"):
            evaluate_on_sealed_test(impostor, final)


def test_the_gate_scope_is_enforced_per_dataset_and_family():
    gate = open_sealed_test_gate("random_forest",
                                 {d: _fake_final(d) for d in PHASE11_DATASETS})
    with pytest.raises(SealedTestError, match="but the gate was opened"):
        evaluate_on_sealed_test(gate, _fake_final("CM1", model="svm"))


def test_evaluate_on_sealed_test_requires_the_gate_as_its_first_argument():
    import inspect

    parameters = list(inspect.signature(evaluate_on_sealed_test).parameters)
    assert parameters[0] == "gate", (
        "the gate must be positional and first, so no call site can reach "
        "test data without producing one")


# ---------------------------------------------------------------------------
# Final fitting, training data only
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_final_fitting_uses_training_data_and_produces_thresholds():
    split = make_split(CHEAP_DATASET, PHASE11_DUPLICATE_POLICY, seed=RANDOM_SEED)
    fitted = fit_final_model(CHEAP_DATASET, CHEAP_MODEL, split=split)

    assert fitted.model == CHEAP_MODEL
    assert fitted.n_train == split.n_train
    assert fitted.n_defective_train == int(split.y_train.sum())
    assert set(fitted.thresholds) >= set(PHASE11_THRESHOLD_REPORTED)
    assert np.isfinite(fitted.primary_threshold)
    # The imputer describes the TRAINING partition, not the whole dataset.
    np.testing.assert_allclose(
        fitted.pipeline.named_steps["impute"].statistics_,
        split.X_train.median().to_numpy(), rtol=1e-9)
    steps = [n for n, _ in fitted.pipeline.steps]
    assert "select" not in steps and "balance" not in steps


@pytest.mark.requires_data
def test_final_fitting_is_reproducible_under_seed_42():
    split = make_split(CHEAP_DATASET, PHASE11_DUPLICATE_POLICY, seed=RANDOM_SEED)
    first = fit_final_model(CHEAP_DATASET, CHEAP_MODEL, split=split)
    second = fit_final_model(CHEAP_DATASET, CHEAP_MODEL, split=split)
    assert first.selected_config == second.selected_config
    assert first.thresholds == second.thresholds


def test_final_fitting_rejects_a_non_candidate_family():
    with pytest.raises(FinalSelectionError):
        fit_final_model("CM1", "knn")


# ---------------------------------------------------------------------------
# A tiny end-to-end ordering check, on a synthetic split
# ---------------------------------------------------------------------------
def test_the_full_order_is_enforced_end_to_end():
    """Selection -> fitting -> gate -> evaluation, with each step refusing early."""
    values = {m: 0.20 for m in GLOBAL_SELECTION_ORDER}
    values["random_forest"] = 0.40
    selected, evidence = select_global_family(_selection_table(values))
    assert selected == "random_forest"

    # Evaluation is unreachable before fitting.
    with pytest.raises(SealedTestError):
        open_sealed_test_gate(selected, {})
    # And unreachable with a partially fitted set.
    with pytest.raises(SealedTestError):
        open_sealed_test_gate(selected, {"CM1": _fake_final("CM1")})
    # Only a complete set opens it.
    gate = open_sealed_test_gate(
        selected, {d: _fake_final(d) for d in PHASE11_DATASETS},
        selection_evidence=json.dumps(evidence, default=str))
    assert gate.selected_model == selected
    assert gate.selection_evidence


# ---------------------------------------------------------------------------
# Runner and artefacts
# ---------------------------------------------------------------------------
def test_the_runner_preflight_persists_nothing(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "FINAL_DIR", tmp_path / "final")
    assert runner.preflight() == 0
    assert not (tmp_path / "final").exists()


def test_the_runner_declares_the_expected_output_paths(runner):
    assert runner.FINAL_DIR.name == "final"
    assert runner.FINAL_MODELS_DIR.name == "models"
    for path in (runner.SELECTION_CSV, runner.HYPERPARAMS_CSV,
                 runner.THRESHOLDS_CSV, runner.TEST_RESULTS_CSV,
                 runner.MODEL_MANIFEST):
        assert path.parent == runner.FINAL_DIR
    assert runner.SELECTION_CSV.name == "global_selection_results.csv"
    assert runner.TEST_RESULTS_CSV.name == "final_test_results.csv"


def test_recompute_selection_is_not_an_automatic_path(runner):
    """8,400 fits must be a deliberate, separately approved run."""
    with pytest.raises(SystemExit, match="separately approved"):
        runner.run_selection(recompute=True)


def test_expected_fit_counts(runner):
    from sdp.tuning import planned_fits

    recompute = sum(planned_fits(m)["total_fits"]
                    for m in GLOBAL_SELECTION_ORDER
                    for _ in PHASE11_DATASETS)
    assert recompute == 8400
    for model in GLOBAL_SELECTION_ORDER:
        per_dataset = planned_fits(model)["candidates"] * 5 + 1
        assert per_dataset in (41, 51, 61)
        assert per_dataset * 5 in (205, 255, 305)


def test_earlier_phase_artefacts_are_intact():
    from sdp.experiment import (CROSS_PROJECT_OOF_DIR, EXPLAINABILITY_DIR,
                                FS_OOF_DIR, OOF_DIR, TUNED_OOF_DIR)

    assert len(sorted(OOF_DIR.glob("*.csv"))) == 340
    assert len(sorted(TUNED_OOF_DIR.glob("*.csv"))) == 70
    assert len(sorted(FS_OOF_DIR.glob("*.csv"))) == 120
    assert len(sorted(CROSS_PROJECT_OOF_DIR.glob("*.csv"))) == 240
    assert len(sorted(EXPLAINABILITY_DIR.glob("*.npz"))) == 60


# ---------------------------------------------------------------------------
# Overwrite safety on the WRITE path, not only in preflight
# ---------------------------------------------------------------------------
class _Args:
    """Stand-in for the argparse namespace the runner builds."""

    def __init__(self, **flags):
        self.all = self.select = self.finalise = self.evaluate = False
        self.preflight = self.recompute_selection = False
        for key, value in flags.items():
            setattr(self, key, value)


def test_stage_resolution_accounts_for_selection_always_running(runner):
    """main() runs selection before any later stage, so the guard must too."""
    assert runner.stages_to_run(_Args(select=True)) == ("select",)
    assert runner.stages_to_run(_Args(finalise=True)) == ("select", "finalise")
    assert runner.stages_to_run(_Args(evaluate=True)) == (
        "select", "finalise", "evaluate")
    assert runner.stages_to_run(_Args(all=True)) == (
        "select", "finalise", "evaluate")


def test_the_five_canonical_names_are_derived_not_retyped(runner):
    assert runner.FINAL_ARTEFACT_NAMES == (
        "global_selection_results.csv", "final_hyperparameters.csv",
        "final_thresholds.csv", "final_test_results.csv",
        "final_model_manifest.json")


def test_a_fresh_directory_permits_every_stage(runner, tmp_path, monkeypatch):
    """The guard must not block a genuinely clean run."""
    fresh = tmp_path / "final"
    monkeypatch.setattr(runner, "FINAL_DIR", fresh)
    monkeypatch.setattr(runner, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "phase11_manifest.json")
    for flags in ({"select": True}, {"finalise": True}, {"evaluate": True},
                  {"all": True}):
        stages = runner.stages_to_run(_Args(**flags))
        runner.assert_outputs_absent(stages)          # must not raise
    assert not fresh.exists()


@pytest.mark.parametrize("flags,culprit", [
    ({"select": True}, "global_selection_results.csv"),
    ({"finalise": True}, "final_hyperparameters.csv"),
    ({"evaluate": True}, "final_test_results.csv"),
    ({"all": True}, "final_thresholds.csv"),
])
def test_an_existing_artefact_causes_refusal(runner, tmp_path, monkeypatch,
                                             flags, culprit):
    fresh = tmp_path / "final"
    fresh.mkdir()
    monkeypatch.setattr(runner, "FINAL_DIR", fresh)
    monkeypatch.setattr(runner, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "phase11_manifest.json")
    (fresh / culprit).write_text("pre-existing research artefact")

    stages = runner.stages_to_run(_Args(**flags))
    with pytest.raises(SystemExit, match="refusing to run"):
        runner.assert_outputs_absent(stages)


def test_refusal_names_the_offending_files_and_offers_no_force(runner,
                                                               tmp_path,
                                                               monkeypatch):
    fresh = tmp_path / "final"
    fresh.mkdir()
    monkeypatch.setattr(runner, "FINAL_DIR", fresh)
    monkeypatch.setattr(runner, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "phase11_manifest.json")
    (fresh / "final_test_results.csv").write_text("sealed-test results")

    with pytest.raises(SystemExit) as raised:
        runner.assert_outputs_absent(("select", "finalise", "evaluate"))
    message = str(raised.value)
    assert "final_test_results.csv" in message
    assert "no --force" in message
    assert not hasattr(runner, "FORCE")      # no automatic override exists


def test_a_fitted_model_artifact_alone_blocks_finalise(runner, tmp_path,
                                                       monkeypatch):
    """Model filenames embed the family, so the directory itself is guarded."""
    fresh = tmp_path / "final"
    (fresh / "models").mkdir(parents=True)
    monkeypatch.setattr(runner, "FINAL_DIR", fresh)
    monkeypatch.setattr(runner, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "phase11_manifest.json")
    (fresh / "models" / "CM1__random_forest__final.joblib").write_bytes(b"x")

    runner.assert_outputs_absent(("select",))        # selection writes no model
    with pytest.raises(SystemExit, match="refusing to run"):
        runner.assert_outputs_absent(("select", "finalise"))


def test_a_mirrored_reports_table_also_blocks(runner, tmp_path, monkeypatch):
    """The reports/tables copies are outputs too, not incidental duplicates."""
    fresh, tables = tmp_path / "final", tmp_path / "tables"
    fresh.mkdir()
    tables.mkdir()
    monkeypatch.setattr(runner, "FINAL_DIR", fresh)
    monkeypatch.setattr(runner, "TABLES_DIR", tables)
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "phase11_manifest.json")
    (tables / "phase11_global_selection.csv").write_text("mirrored table")

    with pytest.raises(SystemExit, match="refusing to run"):
        runner.assert_outputs_absent(("select",))


def test_the_guard_follows_a_monkeypatched_final_dir(runner, tmp_path,
                                                     monkeypatch):
    """The real repository is full; a patched directory must still be seen."""
    monkeypatch.setattr(runner, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "phase11_manifest.json")

    monkeypatch.setattr(runner, "FINAL_DIR", tmp_path / "empty")
    runner.assert_outputs_absent(("select", "finalise", "evaluate"))

    full = tmp_path / "full"
    full.mkdir()
    (full / "final_model_manifest.json").write_text("{}")
    monkeypatch.setattr(runner, "FINAL_DIR", full)
    with pytest.raises(SystemExit):
        runner.assert_outputs_absent(("select",))


def test_refusal_modifies_nothing(runner, tmp_path, monkeypatch):
    """A blocked run must leave every existing artefact byte-identical."""
    import hashlib

    fresh = tmp_path / "final"
    fresh.mkdir()
    monkeypatch.setattr(runner, "FINAL_DIR", fresh)
    monkeypatch.setattr(runner, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "phase11_manifest.json")
    for name in runner.FINAL_ARTEFACT_NAMES:
        (fresh / name).write_text(f"original {name}")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(fresh.iterdir())}

    with pytest.raises(SystemExit):
        runner.assert_outputs_absent(("select", "finalise", "evaluate"))

    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(fresh.iterdir())}
    assert before == after
    assert len(after) == 5


def test_the_real_repository_is_protected_from_every_stage(runner):
    """The completed Phase 11 result must refuse every re-run entry point.

    Reads the real FINAL_DIR deliberately - this is the condition that
    actually matters - but only asks whether files exist. Nothing is written.
    """
    if not runner.SELECTION_CSV.is_file():
        pytest.skip("Phase 11 has not been run in this repository")
    for flags in ({"select": True}, {"finalise": True}, {"evaluate": True},
                  {"all": True}):
        stages = runner.stages_to_run(_Args(**flags))
        with pytest.raises(SystemExit, match="refusing to run"):
            runner.assert_outputs_absent(stages)


def test_preflight_behaviour_is_unchanged(runner, tmp_path, monkeypatch):
    """The guard is additional; preflight still reports the same condition."""
    monkeypatch.setattr(runner, "FINAL_DIR", tmp_path / "final")
    assert runner.preflight() == 0
    assert not (tmp_path / "final").exists()
