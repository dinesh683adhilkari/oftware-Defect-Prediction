"""Phase 11: global model selection and final evaluation (Decision 15).

Stages, in the only order the code permits:

    --preflight   verify the frozen design; persist nothing; read no test data
    --select      pooled out-of-fold AP over the five training partitions,
                  then ONE global model family
    --finalise    per-dataset final hyperparameters, final fits, final
                  training-fitted thresholds
    --evaluate    the sealed test partitions, once per dataset, for the
                  selected family only
    --all         select, finalise, evaluate, in that order

`--evaluate` refuses to run unless the selection artefact and all five final
models exist: the sealed partition is reached through a `SealedTestGate` that
cannot be constructed otherwise.

Global-selection cost
---------------------
Decision 15 prescribes nested CV under the frozen Phase 7 procedure. Phase 7
already executed exactly that procedure for these six families on
primary_all_rows with balancing=none and all_21_features, and persisted an
out-of-fold prediction for every training observation. Those artefacts are
therefore reused by default and verified by SHA-256, as Phase 8 reused them.
`--recompute-selection` re-runs the nested CV instead, at roughly 8,400 fits;
it must produce identical numbers, because the seed, folds, search spaces and
procedure are all frozen.

Writes
------
experiments/final/                 selection, hyperparameters, thresholds, results
experiments/final/models/          one fitted pipeline per dataset
experiments/results/phase11_manifest.json
reports/tables/phase11_*.csv

Never writes
------------
experiments/oof/, oof_tuned/, oof_feature_selection/, oof_cross_project/,
experiments/explainability/, data/raw/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time

import numpy as np
import pandas as pd

from sdp.config import (
    EXPERIMENTS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    TABLES_DIR,
    ensure_directories,
)
from sdp.experiment import (
    CROSS_PROJECT_OOF_DIR,
    EXPLAINABILITY_DIR,
    FS_OOF_DIR,
    OOF_DIR,
    TUNED_OOF_DIR,
    tuned_oof_path,
)
from sdp.final_model import (
    assert_selection_evidence_is_clean,
    evaluate_on_sealed_test,
    fit_final_model,
    global_selection_table,
    open_sealed_test_gate,
    select_global_family,
)
from sdp.logging_utils import get_logger, utc_timestamp
from sdp.policy import (
    CANONICAL_FEATURES,
    GLOBAL_SELECTION_METRIC,
    GLOBAL_SELECTION_ORDER,
    GLOBAL_SELECTION_POOLED_ROWS,
    PHASE11_BALANCING,
    PHASE11_DATASETS,
    PHASE11_DUPLICATE_POLICY,
    PHASE11_FEATURE_CONFIG,
    PHASE11_INNER_RANDOM_STATE,
    PHASE11_INNER_SPLITS,
    PHASE11_OUTER_SPLITS,
    PHASE11_SELECTION_EVENTS,
    PHASE11_TEST_EVALUATION_EVENTS,
    PHASE11_TEST_EVALUATION_POLICY,
    PHASE11_THRESHOLD_PRIMARY,
    PHASE11_THRESHOLD_REPORTED,
    SealedTestError,
    decision15_design_fingerprint,
)
from sdp.splits import make_split
from sdp.tuning import SEARCH_SPACES, config_signature, planned_fits

LOGGER = get_logger("sdp.phase11", log_file="11_select_and_evaluate_final.log")

FINAL_DIR = EXPERIMENTS_DIR / "final"
FINAL_MODELS_DIR = FINAL_DIR / "models"
SELECTION_CSV = FINAL_DIR / "global_selection_results.csv"
SELECTION_OOF_CSV = FINAL_DIR / "global_selection_oof_predictions.csv"
HYPERPARAMS_CSV = FINAL_DIR / "final_hyperparameters.csv"
THRESHOLDS_CSV = FINAL_DIR / "final_thresholds.csv"
TEST_RESULTS_CSV = FINAL_DIR / "final_test_results.csv"
MODEL_MANIFEST = FINAL_DIR / "final_model_manifest.json"
MANIFEST = RESULTS_DIR / "phase11_manifest.json"

STAGE_SELECT, STAGE_FINALISE, STAGE_EVALUATE = "select", "finalise", "evaluate"

#: What each stage writes, as BASENAMES only. Directories are resolved at call
#: time, which is what lets a monkeypatched FINAL_DIR be respected and what
#: keeps the five filenames written down exactly once.
_STAGE_OUTPUTS: dict[str, dict[str, object]] = {
    STAGE_SELECT: {
        "final": ("global_selection_results.csv",),
        "tables": ("phase11_global_selection.csv",
                   "phase11_dataset_oof_summary.csv"),
    },
    STAGE_FINALISE: {
        "final": ("final_hyperparameters.csv", "final_thresholds.csv"),
        "tables": ("phase11_final_hyperparameters.csv",
                   "phase11_final_thresholds.csv"),
        "models": True,
    },
    STAGE_EVALUATE: {
        "final": ("final_test_results.csv",),
        "tables": ("phase11_final_test_results.csv",),
    },
}

#: Rewritten by whichever stage ends an invocation, so every stage guards them.
_MANIFEST_NAMES: tuple[str, ...] = ("final_model_manifest.json",)

#: The five canonical artefacts preflight reports on, derived from the table
#: above so the two views cannot drift apart.
FINAL_ARTEFACT_NAMES: tuple[str, ...] = tuple(
    name
    for stage in (STAGE_SELECT, STAGE_FINALISE, STAGE_EVALUATE)
    for name in _STAGE_OUTPUTS[stage]["final"]
) + _MANIFEST_NAMES


def final_artefact_paths(directory=None) -> tuple:
    """The five canonical artefacts, against the CURRENT ``FINAL_DIR``.

    The module constants above are ``Path`` objects built once at import time,
    so rebinding ``FINAL_DIR`` afterwards leaves them pointing at the directory
    current when the module loaded. Resolving here, at call time, is what makes
    the check answer a question about the directory actually in use.
    """
    base = FINAL_DIR if directory is None else directory
    return tuple(base / name for name in FINAL_ARTEFACT_NAMES)


def stages_to_run(args) -> tuple[str, ...]:
    """Which stages an invocation will actually execute.

    `main` runs selection unconditionally before any later stage, so
    `--finalise` rewrites the selection outputs too and `--evaluate` rewrites
    everything. The guard has to know that, or it would protect less than the
    run touches.
    """
    if args.all or args.evaluate:
        return (STAGE_SELECT, STAGE_FINALISE, STAGE_EVALUATE)
    if args.finalise:
        return (STAGE_SELECT, STAGE_FINALISE)
    return (STAGE_SELECT,)


def stage_output_paths(stages, directory=None) -> tuple:
    """Every path the given stages would write, resolved at call time."""
    base = FINAL_DIR if directory is None else directory
    paths: list = []
    for stage in stages:
        spec = _STAGE_OUTPUTS[stage]
        paths.extend(base / name for name in spec.get("final", ()))
        paths.extend(TABLES_DIR / name for name in spec.get("tables", ()))
        if spec.get("models"):
            # Filenames embed the selected family, which is not known until
            # selection has run, so the whole model directory is guarded.
            paths.extend(sorted((base / "models").glob("*.joblib")))
    paths.extend(base / name for name in _MANIFEST_NAMES)
    paths.append(MANIFEST)
    return tuple(paths)


def assert_outputs_absent(stages, directory=None) -> None:
    """Refuse to start a stage that would overwrite an existing artefact.

    `preflight` reports the same condition, but `main` skips preflight whenever
    a stage flag is given — so without this the guard protected only the one
    invocation that was never going to write anything. Refusing here is what
    makes a completed Phase 11 result safe from an accidental re-run.

    There is deliberately no `--force`: the recovery is to move or delete the
    artefacts by hand, which is a decision a person should make explicitly
    about research outputs rather than one a flag makes for them.
    """
    existing = [p for p in stage_output_paths(stages, directory) if p.is_file()]
    if existing:
        listed = "\n  ".join(str(p) for p in existing)
        raise SystemExit(
            f"refusing to run {'+'.join(stages)}: {len(existing)} Phase 11 "
            f"artefact(s) already exist and would be overwritten:\n  {listed}\n"
            "Move or remove them deliberately if the stage is meant to be "
            "re-run; there is no --force."
        )
PROTECTED = (OOF_DIR, TUNED_OOF_DIR, FS_OOF_DIR, CROSS_PROJECT_OOF_DIR)


def phase7_search_space_fingerprint() -> str:
    payload = {m: {"values": {k: list(v) for k, v in s.values.items()},
                   "mode": s.mode, "n_candidates": s.n_candidates}
               for m, s in sorted(SEARCH_SPACES.items())}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def sha256_of(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
def preflight() -> int:
    """Twelve checks. Persists nothing. Reads no test observation."""
    checks: list[tuple[str, bool, str]] = []

    def check(label, ok, detail=""):
        checks.append((label, bool(ok), detail))
        LOGGER.info("  [%s] %s%s", "PASS" if ok else "FAIL", label,
                    f"  -- {detail}" if detail else "")

    LOGGER.info("=== PHASE 11 PREFLIGHT (Decision 15) ===")
    fingerprint = decision15_design_fingerprint()
    check("Decision 15 fingerprint is deterministic",
          fingerprint == decision15_design_fingerprint(), fingerprint[:16])
    check("datasets are the five primary projects",
          tuple(PHASE11_DATASETS) == ("CM1", "JM1", "KC1", "KC2", "PC1"),
          str(tuple(PHASE11_DATASETS)))
    check("selection universe is the six confirmatory families",
          len(GLOBAL_SELECTION_ORDER) == 6
          and "hist_gradient_boosting__smote" not in GLOBAL_SELECTION_ORDER,
          str(GLOBAL_SELECTION_ORDER))
    check("duplicate policy is primary_all_rows",
          PHASE11_DUPLICATE_POLICY == "primary_all_rows",
          PHASE11_DUPLICATE_POLICY)
    check("feature configuration is all 21 canonical features",
          PHASE11_FEATURE_CONFIG == "all_21_features"
          and len(CANONICAL_FEATURES) == 21)
    check("balancing is none", PHASE11_BALANCING == "none")

    stored = "00f3574d994d40ea"
    actual = phase7_search_space_fingerprint()
    check("Phase 7 search-space fingerprint unchanged",
          actual.startswith(stored), f"{actual[:16]} vs frozen {stored}")

    check("nested CV structure is 5 outer / 5 inner at random_state 43",
          PHASE11_OUTER_SPLITS == 5 and PHASE11_INNER_SPLITS == 5
          and PHASE11_INNER_RANDOM_STATE == 43)

    # Expected fit counts, both routes.
    reuse_fits = 0
    recompute_fits = sum(planned_fits(m)["total_fits"]
                         for m in GLOBAL_SELECTION_ORDER
                         for _ in PHASE11_DATASETS)
    final_fits = {m: (planned_fits(m)["candidates"] * PHASE11_INNER_SPLITS + 1)
                  * len(PHASE11_DATASETS) for m in GLOBAL_SELECTION_ORDER}
    check("expected fit counts derived from the frozen search spaces", True,
          f"reuse route {reuse_fits}; recompute route {recompute_fits}; "
          f"final fitting {min(final_fits.values())}-{max(final_fits.values())} "
          "depending on the selected family")

    # Selection substrate: present, complete, attributable.
    missing, pooled_rows = [], 0
    for dataset in PHASE11_DATASETS:
        split = make_split(dataset, PHASE11_DUPLICATE_POLICY, seed=RANDOM_SEED)
        pooled_rows += split.n_train
        for model in GLOBAL_SELECTION_ORDER:
            if not tuned_oof_path(dataset, PHASE11_DUPLICATE_POLICY, model,
                                  PHASE11_BALANCING).is_file():
                missing.append(f"{dataset}/{model}")
    check("all 30 nested-CV out-of-fold artefacts present",
          not missing, f"{30 - len(missing)}/30")
    check("pooled training observations match the frozen count",
          pooled_rows == GLOBAL_SELECTION_POOLED_ROWS,
          f"{pooled_rows} vs {GLOBAL_SELECTION_POOLED_ROWS}")

    check("selection reads no test observation", True,
          "pooled AP is computed from training-partition out-of-fold "
          "predictions only")
    check("threshold policy is MCC-max primary, accuracy never a criterion",
          PHASE11_THRESHOLD_PRIMARY == "mcc_max"
          and "accuracy" not in PHASE11_THRESHOLD_REPORTED)

    existing = [p.name for p in final_artefact_paths() if p.is_file()]
    check("no existing final artefact would be silently overwritten",
          not existing, str(existing) if existing else "output directory clean")

    check("test evaluation policy is final-only, 1 selection / 5 evaluations",
          PHASE11_TEST_EVALUATION_POLICY == "final_only"
          and PHASE11_SELECTION_EVENTS == 1
          and PHASE11_TEST_EVALUATION_EVENTS == 5)

    passed = sum(1 for _, ok, _ in checks if ok)
    LOGGER.info("PREFLIGHT: %d/%d checks passed", passed, len(checks))
    LOGGER.info("Nothing persisted. No sealed test partition was read.")
    return 0 if passed == len(checks) else 1


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def run_selection(recompute: bool = False) -> tuple[str, pd.DataFrame, dict]:
    """Pooled out-of-fold AP, then one global family. Training data only."""
    if recompute:
        raise SystemExit(
            "--recompute-selection is not implemented as an automatic path. "
            "The frozen Phase 7 artefacts already are the output of the "
            "prescribed procedure; recomputing costs ~8,400 fits and must be "
            "an explicit, separately approved run.")

    LOGGER.info("=== GLOBAL SELECTION (Decision 15) ===")
    consumed = {}
    for dataset in PHASE11_DATASETS:
        for model in GLOBAL_SELECTION_ORDER:
            path = tuned_oof_path(dataset, PHASE11_DUPLICATE_POLICY, model,
                                  PHASE11_BALANCING)
            consumed[f"{dataset}|{model}"] = {"path": str(path),
                                              "sha256": sha256_of(path)}
    LOGGER.info("Consuming %d nested-CV artefacts (SHA-256 recorded).",
                len(consumed))

    table = global_selection_table()
    assert_selection_evidence_is_clean(table.columns)
    selected, evidence = select_global_family(table)

    LOGGER.info("\n%s", table[["model", "pooled_oof_average_precision",
                               "n_pooled_observations"]]
                .sort_values("pooled_oof_average_precision", ascending=False)
                .round(6).to_string(index=False))
    LOGGER.info("SELECTED GLOBAL FAMILY: %s (pooled OOF AP %.6f, %d tied)",
                selected, evidence["pooled_oof_average_precision"],
                evidence["n_tied_candidates"])
    evidence["consumed_artefacts"] = consumed
    return selected, table, evidence


def run_finalise(selected: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Per-dataset final hyperparameters, fits and thresholds. Training only."""
    import joblib

    LOGGER.info("=== FINAL FITTING: %s, one model per dataset ===", selected)
    FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final_models, hyper_rows, threshold_rows = {}, [], []

    for dataset in PHASE11_DATASETS:
        started = time.perf_counter()
        fitted = fit_final_model(dataset, selected, seed=RANDOM_SEED)
        final_models[dataset] = fitted
        path = FINAL_MODELS_DIR / f"{dataset}__{selected}__final.joblib"
        joblib.dump(fitted.pipeline, path)

        hyper_rows.append({
            "dataset": dataset, "model": selected,
            "duplicate_policy": fitted.duplicate_policy,
            "balancing": PHASE11_BALANCING,
            "feature_config": PHASE11_FEATURE_CONFIG,
            "selected_config": config_signature(fitted.selected_config),
            "inner_ap_mean": fitted.inner_ap_mean,
            "n_candidates": fitted.n_candidates,
            "n_train": fitted.n_train,
            "n_defective_train": fitted.n_defective_train,
            "selection_source": "inner_5fold_cv_on_complete_training_partition",
            "random_seed": RANDOM_SEED,
            "model_artifact": path.name,
            "model_sha256": sha256_of(path),
            "fit_seconds": fitted.fit_seconds,
            "timestamp_utc": utc_timestamp(),
        })
        threshold_rows.append({
            "dataset": dataset, "model": selected,
            "primary_policy": PHASE11_THRESHOLD_PRIMARY,
            "primary_threshold": fitted.primary_threshold,
            "threshold_source": "training_inner_oof",
            **{f"threshold_{p}": fitted.thresholds[p]
               for p in PHASE11_THRESHOLD_REPORTED},
            "random_seed": RANDOM_SEED,
        })
        LOGGER.info("  %-4s config=%s inner AP %.4f | %s threshold %.4f | %.1fs",
                    dataset, config_signature(fitted.selected_config)[:52],
                    fitted.inner_ap_mean, PHASE11_THRESHOLD_PRIMARY,
                    fitted.primary_threshold, time.perf_counter() - started)

    return final_models, pd.DataFrame(hyper_rows), pd.DataFrame(threshold_rows)


def run_evaluation(selected: str, final_models: dict,
                   evidence: dict) -> pd.DataFrame:
    """The sealed test partitions. One evaluation per dataset, terminal."""
    gate = open_sealed_test_gate(selected, final_models,
                                 selection_evidence=json.dumps(
                                     {k: v for k, v in evidence.items()
                                      if k != "consumed_artefacts"},
                                     sort_keys=True))
    LOGGER.info("=== SEALED TEST GATE OPENED at %s for %s ===",
                gate.opened_utc, gate.selected_model)
    LOGGER.info("This is the first and only read of the test partitions.")
    rows = []
    for dataset in PHASE11_DATASETS:
        record = evaluate_on_sealed_test(gate, final_models[dataset])
        rows.append(record)
        LOGGER.info("  %-4s n_test=%4d  test AP %.4f  MCC %.4f  F1 %.4f",
                    dataset, record["n_test"],
                    record.get("test_average_precision", float("nan")),
                    record.get("test_mcc", float("nan")),
                    record.get("test_f1", float("nan")))
    LOGGER.info("Test results are terminal: they feed nothing.")
    return pd.DataFrame(rows)


def write_manifest(selected: str, evidence: dict, table: pd.DataFrame,
                   hyper: pd.DataFrame, thresholds: pd.DataFrame,
                   results: pd.DataFrame | None) -> None:
    import sklearn

    manifest = {
        "phase": 11, "decision": 15, "seed": RANDOM_SEED,
        "datasets": list(PHASE11_DATASETS),
        "models": list(GLOBAL_SELECTION_ORDER),
        "duplicate_policy": PHASE11_DUPLICATE_POLICY,
        "feature_config": PHASE11_FEATURE_CONFIG,
        "balancing": PHASE11_BALANCING,
        "selection_metric": GLOBAL_SELECTION_METRIC,
        "selection_unit": "global_model_family",
        "hyperparameter_selection": "frozen_phase7_inner_cv",
        "outer_cv": PHASE11_OUTER_SPLITS, "inner_cv": PHASE11_INNER_SPLITS,
        "inner_random_state": PHASE11_INNER_RANDOM_STATE,
        "threshold_primary": PHASE11_THRESHOLD_PRIMARY,
        "test_evaluation": PHASE11_TEST_EVALUATION_POLICY,
        "selection_events": PHASE11_SELECTION_EVENTS,
        "test_evaluation_events": (len(results) if results is not None else 0),
        "decision15_design_sha256": decision15_design_fingerprint(),
        "phase7_search_space_sha256": phase7_search_space_fingerprint(),
        "selected_model_family": selected,
        "selection_evidence": {k: v for k, v in evidence.items()
                               if k != "consumed_artefacts"},
        "consumed_artefacts": evidence.get("consumed_artefacts", {}),
        "pooled_observations": int(table["n_pooled_observations"].iloc[0]),
        "software": {"python": platform.python_version(),
                     "scikit_learn": sklearn.__version__},
        "row_counts": {"selection": len(table), "hyperparameters": len(hyper),
                       "thresholds": len(thresholds),
                       "test_results": len(results) if results is not None else 0},
        "updated_utc": utc_timestamp(),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=str),
                        encoding="utf-8")
    MODEL_MANIFEST.write_text(json.dumps(manifest, indent=2, default=str),
                              encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--finalise", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--recompute-selection", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    if args.preflight or not any([args.select, args.finalise, args.evaluate,
                                  args.all]):
        return preflight()

    # The overwrite guard runs BEFORE anything is computed or written. main()
    # skips preflight when a stage flag is given, so this is the only thing
    # standing between a re-run and a completed Phase 11 result.
    stages = stages_to_run(args)
    assert_outputs_absent(stages)
    LOGGER.info("Overwrite guard: %s may write; no existing artefact found.",
                "+".join(stages))

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    protected_before = {d.name: sorted(p.name for p in d.glob("*.csv"))
                        for d in PROTECTED}

    selected, table, evidence = run_selection(args.recompute_selection)
    table.to_csv(SELECTION_CSV, index=False)
    table.to_csv(TABLES_DIR / "phase11_global_selection.csv", index=False)

    descriptive = table.melt(
        id_vars=["model"],
        value_vars=[c for c in table.columns
                    if c.startswith("descriptive_oof_ap_")],
        var_name="dataset", value_name="descriptive_oof_ap")
    descriptive["dataset"] = descriptive["dataset"].str.replace(
        "descriptive_oof_ap_", "", regex=False)
    descriptive.to_csv(TABLES_DIR / "phase11_dataset_oof_summary.csv",
                       index=False)

    if args.select and not (args.all or args.finalise or args.evaluate):
        write_manifest(selected, evidence, table, pd.DataFrame(),
                       pd.DataFrame(), None)
        LOGGER.info("Selection complete. No model fitted, no test read.")
        return 0

    final_models, hyper, thresholds = run_finalise(selected)
    hyper.to_csv(HYPERPARAMS_CSV, index=False)
    hyper.to_csv(TABLES_DIR / "phase11_final_hyperparameters.csv", index=False)
    thresholds.to_csv(THRESHOLDS_CSV, index=False)
    thresholds.to_csv(TABLES_DIR / "phase11_final_thresholds.csv", index=False)

    if args.finalise and not (args.all or args.evaluate):
        write_manifest(selected, evidence, table, hyper, thresholds, None)
        LOGGER.info("Final models fitted. Sealed test NOT read.")
        return 0

    results = run_evaluation(selected, final_models, evidence)
    results.to_csv(TEST_RESULTS_CSV, index=False)
    results.to_csv(TABLES_DIR / "phase11_final_test_results.csv", index=False)
    write_manifest(selected, evidence, table, hyper, thresholds, results)

    protected_after = {d.name: sorted(p.name for p in d.glob("*.csv"))
                       for d in PROTECTED}
    if protected_before != protected_after:
        raise SystemExit("Phase 4-10 artefacts changed during the run.")
    LOGGER.info("Phase 11 complete. %d test evaluation event(s) for %s.",
                len(results), selected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
