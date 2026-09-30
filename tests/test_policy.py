"""Tests that enforce the Phase 3 methodology freeze.

These are not ordinary unit tests. They exist so that **changing a frozen
methodological decision breaks the build**, forcing the change to be deliberate,
visible in a diff, and accompanied by an update to
``reports/eda/phase3_methodology_freeze.md``.

If a test in this file fails, the correct response is almost never to edit the
test. It is either to revert the change, or to follow the amendment procedure at
the end of the freeze document.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from sdp.config import PROJECT_ROOT, TARGET_COLUMN
from sdp.datasets import CANONICAL_FEATURES, PRIMARY_DATASETS, load_dataset, sha256_of
from sdp.policy import (
    CONFIDENCE_LEVEL,
    DECISIONS,
    DECISIONS_BY_NUMBER,
    DERIVED_DIR,
    DUPLICATE_POLICIES,
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
    FREEZE_DOCUMENT,
    METHODOLOGY_FROZEN_AGAINST_COMMIT,
    METHODOLOGY_FROZEN_ON,
    PolicyError,
    apply_duplicate_policy,
    assert_policy_invariants,
    MIN_ATTAINABLE_P_FIVE_DATASETS,
    MULTIPLICITY_CORRECTION,
    PRACTICAL_SIGNIFICANCE_THRESHOLD,
    PRE_DECLARED_COMPARISONS,
    PRIMARY_THRESHOLD_POLICY,
    THRESHOLD_POLICIES,
    conflict_group_count,
    derived_path,
    policy_summary,
    removed_row_indices,
    validate_policy,
    validate_threshold_policy,
)
from tests.test_eda import make_frame

FREEZE_PATH = PROJECT_ROOT / FREEZE_DOCUMENT


# ---------------------------------------------------------------------------
# The freeze itself
# ---------------------------------------------------------------------------
def test_exactly_fifteen_decisions_are_frozen() -> None:
    """Seven from Phase 3, then one or two per phase: 5, 6, 7 and 8.

    The count is pinned so that a decision cannot be added without the
    addition being deliberate: every new one must also be written into the
    freeze register and given a rationale, which the tests below check. Having
    to edit this line is the point, not an inconvenience.
    """
    assert len(DECISIONS) == 15
    assert [d.number for d in DECISIONS] == list(range(1, 16))
    assert DECISIONS[10].title == "Hyperparameter tuning"
    assert DECISIONS[11].title == "Feature selection"
    assert DECISIONS[12].title == "Cross-project evaluation"
    assert DECISIONS[13].title == "Explainability"
    assert DECISIONS[14].number == 15


def test_decisions_one_to_seven_are_unchanged_by_later_phases() -> None:
    """Phases 5 and 6 ADDED decisions; the original seven are untouched."""
    titles = {d.number: d.title for d in DECISIONS}
    assert titles[1] == "Duplicate policy"
    assert titles[2] == "Conflicting labels"
    assert titles[3] == "Status of the D\'\' (D2) datasets"
    assert titles[4] == "JM1 missing values"
    assert titles[5] == "PC1 rows recording loc = 0"
    assert titles[6] == "Skewness, outliers and scaling"
    assert titles[7] == "KC1 / KC2 reporting caveat"
    assert titles[8] == "Decision-threshold policy"
    assert titles[9] == "Statistical comparison protocol"
    assert titles[10] == "Class-imbalance handling"


def test_decision_8_forbids_accuracy_and_test_set_thresholds() -> None:
    decision = DECISIONS_BY_NUMBER[8]
    joined = " ".join(decision.forbidden)
    assert "accuracy" in joined
    assert "sealed test set" in joined
    assert "outer validation folds" in joined


def test_decision_9_forbids_the_tests_the_design_cannot_support() -> None:
    decision = DECISIONS_BY_NUMBER[9]
    joined = " ".join(decision.forbidden)
    assert "paired t-tests" in joined
    assert "p < 0.05" in joined
    assert "practical-significance threshold" in joined


def test_every_decision_is_fully_documented() -> None:
    """A decision without a rationale or evidence is not a frozen decision."""
    for decision in DECISIONS:
        assert decision.title.strip()
        assert len(decision.decision) > 40, decision.number
        assert len(decision.rationale) > 80, decision.number
        assert decision.forbidden, decision.number
        assert decision.evidence.strip(), decision.number


def test_freeze_metadata_is_recorded() -> None:
    assert METHODOLOGY_FROZEN_ON == "2026-09-05"
    assert re.fullmatch(r"[0-9a-f]{40}", METHODOLOGY_FROZEN_AGAINST_COMMIT)


def test_freeze_document_exists_and_covers_every_decision() -> None:
    """The prose record and the code record must not drift apart."""
    assert FREEZE_PATH.is_file(), f"{FREEZE_DOCUMENT} is missing"
    text = FREEZE_PATH.read_text(encoding="utf-8")
    assert "FROZEN" in text
    assert METHODOLOGY_FROZEN_ON in text
    assert METHODOLOGY_FROZEN_AGAINST_COMMIT[:7] in text
    for decision in DECISIONS:
        assert f"Decision {decision.number}" in text, decision.number


def test_policy_summary_is_serialisable_for_experiment_records() -> None:
    import json

    summary = policy_summary()
    assert json.loads(json.dumps(summary))["duplicate_policies"] == list(
        DUPLICATE_POLICIES
    )


# ---------------------------------------------------------------------------
# Decision 1 - the closed set of duplicate policies
# ---------------------------------------------------------------------------
def test_duplicate_policy_set_is_closed_at_exactly_two() -> None:
    """Adding a third track is a methodological change, not a code change."""
    assert DUPLICATE_POLICIES == (
        DUPLICATE_POLICY_PRIMARY,
        DUPLICATE_POLICY_SENSITIVITY,
    )
    assert DUPLICATE_POLICY_PRIMARY == "primary_all_rows"
    assert DUPLICATE_POLICY_SENSITIVITY == "sensitivity_exact_dedup"


def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(PolicyError, match="Unknown duplicate policy"):
        validate_policy("drop_conflicts")


def test_primary_track_removes_nothing() -> None:
    frame = make_frame([{"loc": 1.0}] * 4 + [{"loc": 2.0}])
    result = apply_duplicate_policy(frame, DUPLICATE_POLICY_PRIMARY)
    pd.testing.assert_frame_equal(result, frame)
    assert removed_row_indices(frame, DUPLICATE_POLICY_PRIMARY) == []


def test_sensitivity_track_removes_exact_duplicates_only() -> None:
    frame = make_frame([
        {"loc": 1.0, TARGET_COLUMN: 0},
        {"loc": 1.0, TARGET_COLUMN: 0},     # exact duplicate -> removed
        {"loc": 1.0, TARGET_COLUMN: 1},     # same features, other label -> KEPT
        {"loc": 2.0, TARGET_COLUMN: 0},
    ])
    result = apply_duplicate_policy(frame, DUPLICATE_POLICY_SENSITIVITY)
    assert len(result) == 3
    assert removed_row_indices(frame, DUPLICATE_POLICY_SENSITIVITY) == [1]


def test_applying_a_policy_never_mutates_the_input() -> None:
    frame = make_frame([{"loc": 1.0}] * 3 + [{"loc": 2.0}])
    before = frame.copy(deep=True)
    for policy in DUPLICATE_POLICIES:
        apply_duplicate_policy(frame, policy)
    pd.testing.assert_frame_equal(frame, before)


def test_no_policy_alters_the_feature_schema() -> None:
    frame = make_frame([{"loc": float(i)} for i in range(5)])
    for policy in DUPLICATE_POLICIES:
        result = apply_duplicate_policy(frame, policy)
        assert list(result.columns) == list(CANONICAL_FEATURES) + [TARGET_COLUMN]


# ---------------------------------------------------------------------------
# Decision 2 - conflicting labels survive both tracks
# ---------------------------------------------------------------------------
def test_conflict_groups_survive_de_duplication() -> None:
    """A conflict group must reduce to one row per label, never disappear."""
    frame = make_frame(
        [{"loc": 1.0, TARGET_COLUMN: 0}] * 5
        + [{"loc": 1.0, TARGET_COLUMN: 1}] * 3
        + [{"loc": 2.0, TARGET_COLUMN: 0}]
    )
    assert conflict_group_count(frame) == 1

    result = apply_duplicate_policy(frame, DUPLICATE_POLICY_SENSITIVITY)
    assert len(result) == 3                      # (1,0), (1,1), (2,0)
    assert conflict_group_count(result) == 1     # the conflict is still there


def test_invariant_check_rejects_removal_of_conflicts() -> None:
    """A hand-rolled 'cleaning' that drops conflicts must be caught."""
    frame = make_frame(
        [{"loc": 1.0, TARGET_COLUMN: 0}, {"loc": 1.0, TARGET_COLUMN: 1},
         {"loc": 2.0, TARGET_COLUMN: 0}]
    )
    conflicts_removed = frame[frame["loc"] != 1.0]
    with pytest.raises(PolicyError, match="Decision 2 violated"):
        assert_policy_invariants(frame, conflicts_removed,
                                 DUPLICATE_POLICY_SENSITIVITY)


def test_invariant_check_rejects_over_removal() -> None:
    """Removing more than the exact duplicates means near-duplicates went too."""
    frame = make_frame([{"loc": 1.0}, {"loc": 1.0}, {"loc": 2.0}, {"loc": 3.0}])
    too_few = apply_duplicate_policy(frame, DUPLICATE_POLICY_SENSITIVITY).iloc[:-1]
    with pytest.raises(PolicyError, match="Decision 1 violated"):
        assert_policy_invariants(frame, too_few, DUPLICATE_POLICY_SENSITIVITY)


def test_invariant_check_rejects_a_primary_track_that_drops_rows() -> None:
    frame = make_frame([{"loc": 1.0}, {"loc": 1.0}, {"loc": 2.0}])
    with pytest.raises(PolicyError, match="Decision 1 violated"):
        assert_policy_invariants(frame, frame.iloc[:2], DUPLICATE_POLICY_PRIMARY)


# ---------------------------------------------------------------------------
# The derived datasets on disk
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
class TestDerivedDatasets:
    """The sensitivity track as actually built by the pipeline."""

    EXPECTED = {
        # dataset: (rows_before, rows_after, conflict_groups)
        "CM1": (505, 456, 1),
        "JM1": (10885, 8912, 88),
        "KC1": (2109, 1212, 20),
        "KC2": (522, 375, 6),
        "PC1": (1109, 954, 6),
    }

    def _skip_if_missing(self, dataset: str) -> Path:
        path = derived_path(dataset)
        if not path.is_file():
            pytest.skip("run scripts/03_build_derived_datasets.py first")
        return path

    @pytest.mark.parametrize("dataset", sorted(EXPECTED))
    def test_derived_dataset_has_the_frozen_shape(self, dataset: str) -> None:
        path = self._skip_if_missing(dataset)
        rows_before, rows_after, conflicts = self.EXPECTED[dataset]

        derived = pd.read_csv(path)
        assert len(derived) == rows_after
        assert list(derived.columns) == list(CANONICAL_FEATURES) + [TARGET_COLUMN]
        assert conflict_group_count(derived) == conflicts, (
            "Decision 2: conflicting-label groups must survive de-duplication"
        )
        assert len(load_dataset(dataset)) == rows_before

    @pytest.mark.parametrize("dataset", sorted(EXPECTED))
    def test_derived_dataset_round_trips_through_csv(self, dataset: str) -> None:
        """CSV must reproduce the in-memory frame exactly, or it is not the data."""
        self._skip_if_missing(dataset)
        expected = apply_duplicate_policy(load_dataset(dataset),
                                          DUPLICATE_POLICY_SENSITIVITY)
        actual = pd.read_csv(derived_path(dataset))
        pd.testing.assert_frame_equal(
            actual.astype(expected.dtypes.to_dict()), expected
        )

    @pytest.mark.parametrize("dataset", sorted(EXPECTED))
    def test_derived_dataset_matches_its_checksum(self, dataset: str) -> None:
        path = self._skip_if_missing(dataset)
        manifest = DERIVED_DIR / "MANIFEST.sha256"
        if not manifest.is_file():
            pytest.skip("derived manifest not built")
        recorded = {
            line.split("  ")[1].strip(): line.split("  ")[0]
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }
        assert sha256_of(path) == recorded[path.name]

    def test_provenance_records_how_each_file_was_produced(self) -> None:
        import json

        provenance_path = DERIVED_DIR / "PROVENANCE.json"
        if not provenance_path.is_file():
            pytest.skip("run scripts/03_build_derived_datasets.py first")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

        assert provenance["randomness_used"] is False
        assert provenance["primary_track"]["materialised"] is False
        datasets = provenance["sensitivity_track"]["datasets"]
        assert {d["dataset"] for d in datasets} == set(self.EXPECTED)
        for record in datasets:
            assert record["source_sha256"]
            assert record["derived_sha256"]
            assert "drop_duplicates" in record["transformation"]
            # Decision 2, recorded per dataset
            assert record["conflict_groups_before"] == record["conflict_groups_after"]
            # Decision 4: JM1's incomplete rows survive into the sensitivity track
            if record["dataset"] == "JM1":
                assert record["rows_with_missing_before"] == 5
                assert record["rows_with_missing_after"] == 5


# ---------------------------------------------------------------------------
# Decisions 3, 4, 5 - what must still be present in the primary data
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_decision_3_primary_population_is_the_five_originals() -> None:
    assert [s.name for s in PRIMARY_DATASETS] == ["CM1", "JM1", "KC1", "KC2", "PC1"]
    assert all(s.role == "primary" for s in PRIMARY_DATASETS)


@pytest.mark.requires_data
def test_decision_4_jm1_missing_rows_are_still_present() -> None:
    jm1 = load_dataset("JM1")
    assert int(jm1[list(CANONICAL_FEATURES)].isna().any(axis=1).sum()) == 5


@pytest.mark.requires_data
def test_decision_5_pc1_loc_zero_rows_are_still_present() -> None:
    pc1 = load_dataset("PC1")
    assert int((pc1["loc"] <= 0).sum()) == 48


@pytest.mark.requires_data
def test_decision_2_conflict_groups_are_still_present_in_primary_data() -> None:
    expected = {"CM1": 1, "JM1": 88, "KC1": 20, "KC2": 6, "PC1": 6}
    for dataset, count in expected.items():
        assert conflict_group_count(load_dataset(dataset)) == count, dataset


# ---------------------------------------------------------------------------
# Decisions 8 and 9 as frozen constants
# ---------------------------------------------------------------------------
def test_threshold_policy_constants_are_frozen() -> None:
    assert THRESHOLD_POLICIES == (
        "fixed_0.5", "mcc_max", "f1_max", "budget_top10", "budget_top20",
    )
    assert PRIMARY_THRESHOLD_POLICY == "mcc_max"
    assert validate_threshold_policy("mcc_max") == "mcc_max"


def test_statistical_protocol_constants_are_frozen() -> None:
    assert PRE_DECLARED_COMPARISONS == (
        ("random_forest", "majority"),
        ("random_forest", "logistic_regression"),
        ("random_forest", "hist_gradient_boosting"),
        ("random_forest", "xgboost"),
    )
    assert CONFIDENCE_LEVEL == 0.95
    assert MULTIPLICITY_CORRECTION == "holm"
    assert MIN_ATTAINABLE_P_FIVE_DATASETS == 0.0625


def test_no_practical_significance_threshold_was_invented() -> None:
    """Rejected as arbitrary; no grounded value exists in this repository."""
    assert PRACTICAL_SIGNIFICANCE_THRESHOLD is None


def test_freeze_document_records_decisions_8_and_9() -> None:
    text = FREEZE_PATH.read_text(encoding="utf-8")
    assert "Decision 8" in text
    assert "Decision 9" in text
    assert "mcc_max" in text or "MCC" in text
    assert "0.0625" in text
