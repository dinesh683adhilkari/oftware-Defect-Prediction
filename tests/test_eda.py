"""Phase 3 tests: exploratory-analysis functions.

Two kinds of test here:

* **Known-answer tests** on small synthetic frames, where the correct duplicate,
  conflict and outlier counts can be worked out by hand. Testing these against
  the real datasets would only assert that the code agrees with itself.
* **Guarantee tests** that the analysis is non-destructive. Phase 3 promises to
  observe without modifying; that promise is only worth having if it is checked.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sdp.config import TARGET_COLUMN
from sdp.datasets import PRIMARY_DATASETS, load_dataset
from sdp.eda import (
    CORRELATION_THRESHOLD,
    FEATURES,
    class_balance,
    conflict_detail,
    correlation_summary,
    dataset_overview,
    duplicate_analysis,
    duplicate_columns,
    feature_redundancy,
    feature_summary,
    halstead_identity_analysis,
    missing_value_analysis,
    near_duplicate_analysis,
    nearest_other_neighbour,
    raw_vs_cleaned,
    robust_scaled_matrix,
    skewness_outliers,
    zero_loc_analysis,
)


def make_frame(rows: list[dict[str, float]]) -> pd.DataFrame:
    """Build a canonical-schema frame from partial specifications.

    Unspecified metrics default to 1.0 so that rows differ only where the test
    intends them to.
    """
    records = []
    for row in rows:
        record = dict.fromkeys(FEATURES, 1.0)
        record[TARGET_COLUMN] = 0
        record.update(row)
        records.append(record)
    frame = pd.DataFrame(records)[[*FEATURES, TARGET_COLUMN]]
    return frame.astype({c: "float64" for c in FEATURES})


# ---------------------------------------------------------------------------
# Duplicate and conflict structure - known answers
# ---------------------------------------------------------------------------
@pytest.fixture
def crafted() -> pd.DataFrame:
    """Nine rows with a hand-computed duplicate structure.

    - loc=1: three rows, all label 0            -> consistent group, 2 exact dupes
    - loc=2: two rows, labels 0 and 1           -> conflict group
    - loc=3: two identical rows, label 1        -> consistent group, 1 exact dupe
    - loc=4, loc=5: one row each                -> singletons

    Totals: 9 rows, 3 exact duplicates, 5 distinct feature vectors,
    3 groups of size > 1, 2 consistent, 1 conflict, 2 conflicting rows.
    """
    return make_frame([
        {"loc": 1.0, TARGET_COLUMN: 0},
        {"loc": 1.0, TARGET_COLUMN: 0},
        {"loc": 1.0, TARGET_COLUMN: 0},
        {"loc": 2.0, TARGET_COLUMN: 0},
        {"loc": 2.0, TARGET_COLUMN: 1},
        {"loc": 3.0, TARGET_COLUMN: 1},
        {"loc": 3.0, TARGET_COLUMN: 1},
        {"loc": 4.0, TARGET_COLUMN: 0},
        {"loc": 5.0, TARGET_COLUMN: 1},
    ])


def test_duplicate_analysis_known_answer(crafted: pd.DataFrame) -> None:
    result = duplicate_analysis(crafted, "CRAFTED")
    assert result["n_rows"] == 9
    assert result["n_exact_duplicate_rows"] == 3
    assert result["n_distinct_feature_vectors"] == 5
    assert result["n_feature_identical_groups_gt1"] == 3
    assert result["n_rows_in_feature_identical_groups"] == 7
    assert result["n_consistent_groups"] == 2
    assert result["n_conflict_groups"] == 1
    assert result["n_conflict_rows"] == 2
    assert result["largest_group_size"] == 3


def test_duplicate_hypotheticals_are_arithmetically_consistent(
    crafted: pd.DataFrame,
) -> None:
    """The hypotheticals must describe real subsets, not invented numbers."""
    result = duplicate_analysis(crafted, "CRAFTED")
    # B: drop exact duplicates -> the 5 distinct (features, label) combinations
    #    are loc=1/0, loc=2/0, loc=2/1, loc=3/1, loc=4/0, loc=5/1 -> 6 rows.
    assert result["hyp_b_rows_drop_exact_dupes"] == 6
    assert result["hyp_b_rows_removed"] == 3
    # C: additionally drop the conflict group (loc=2) -> 4 rows.
    assert result["hyp_c_rows_drop_dupes_and_conflicts"] == 4
    assert result["hyp_c_rows_removed"] == 5
    for key in ("hyp_b_rows_drop_exact_dupes", "hyp_c_rows_drop_dupes_and_conflicts"):
        assert 0 < result[key] <= result["n_rows"]


def test_conflict_detail_lists_only_conflicting_groups(crafted: pd.DataFrame) -> None:
    detail = conflict_detail(crafted, "CRAFTED")
    assert len(detail) == 1
    row = detail.iloc[0]
    assert row["n_rows"] == 2
    assert row["n_defective"] == 1
    assert row["n_non_defective"] == 1
    assert row["loc"] == 2.0


def test_conflict_detail_is_empty_when_there_are_no_conflicts() -> None:
    clean = make_frame([{"loc": float(i)} for i in range(5)])
    assert conflict_detail(clean, "CLEAN").empty


def test_no_conflicts_means_hypothetical_c_equals_b() -> None:
    clean = make_frame([{"loc": 1.0}, {"loc": 1.0}, {"loc": 2.0}])
    result = duplicate_analysis(clean, "CLEAN")
    assert result["hyp_c_rows_drop_dupes_and_conflicts"] == \
        result["hyp_b_rows_drop_exact_dupes"]


# ---------------------------------------------------------------------------
# Nearest-neighbour helpers - regression test for a real bug
# ---------------------------------------------------------------------------
def test_nearest_other_neighbour_never_returns_the_row_itself() -> None:
    """Regression test.

    When a row has an exact twin, both sit at distance 0, and scikit-learn
    returns tied neighbours in index order - so for the higher-indexed member,
    ``kneighbors(...)[1][:, 1]`` is the row itself. Reading that column blindly
    made every such row appear to agree with its own label, and produced a
    label-disagreement rate of exactly 50.00% on all five datasets.
    """
    Z = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0], [9.0, 9.0]])
    distances, indices = nearest_other_neighbour(Z)

    assert (indices != np.arange(len(Z))).all(), "a row was matched with itself"
    assert distances[0] == 0.0 and indices[0] == 1
    assert distances[1] == 0.0 and indices[1] == 0


def test_near_duplicate_label_disagreement_is_total_at_zero_distance() -> None:
    """A conflict pair survives de-duplication as two rows at distance 0 apart.

    Both carry different labels by definition, so disagreement at distance 0 must
    be 100% - not 50%, which was the signature of the self-match bug.
    """
    frame = make_frame([
        {"loc": 1.0, TARGET_COLUMN: 0},
        {"loc": 1.0, TARGET_COLUMN: 1},
        {"loc": 40.0, TARGET_COLUMN: 0},
        {"loc": 80.0, TARGET_COLUMN: 1},
        {"loc": 120.0, TARGET_COLUMN: 0},
    ])
    result = near_duplicate_analysis(frame, "CRAFTED")
    assert result["n_within_0.01"] == 2
    assert result["label_disagree_pct_within_0.01"] == 100.0


def test_robust_scaled_matrix_drops_constant_features_only() -> None:
    frame = make_frame([{"loc": float(i)} for i in range(6)])
    Z, index, n_used = robust_scaled_matrix(frame)
    # every metric except loc was left at its default 1.0, so all are constant
    assert n_used == 1
    assert Z.shape == (6, 1)
    assert len(index) == 6


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
def test_skewness_outliers_uses_the_tukey_fence() -> None:
    """A single extreme value must fall outside Q3 + 1.5 x IQR."""
    frame = make_frame([{"loc": v} for v in [1, 2, 3, 4, 5, 6, 7, 8, 1000]])
    table = skewness_outliers(frame, "CRAFTED").set_index("feature")
    loc = table.loc["loc"]
    assert loc["n_outliers_high"] == 1
    assert loc["n_outliers_low"] == 0
    assert loc["skewness"] > 0
    assert loc["iqr"] == pytest.approx(loc["q3"] - loc["q1"])
    assert loc["upper_fence"] == pytest.approx(loc["q3"] + 1.5 * loc["iqr"])


def test_feature_summary_reports_every_feature_once() -> None:
    frame = make_frame([{"loc": float(i)} for i in range(10)])
    summary = feature_summary(frame, "CRAFTED")
    assert len(summary) == len(FEATURES)
    assert set(summary["feature"]) == set(FEATURES)
    assert summary["n_missing"].sum() == 0


def test_class_balance_matches_hand_computation() -> None:
    frame = make_frame([{TARGET_COLUMN: 1}] * 3 + [{TARGET_COLUMN: 0}] * 7)
    result = class_balance(frame, "CRAFTED")
    assert result["n_defective"] == 3
    assert result["n_non_defective"] == 7
    assert result["pct_defective"] == pytest.approx(30.0)
    assert result["imbalance_ratio_neg_per_pos"] == pytest.approx(7 / 3)
    assert result["majority_baseline_accuracy_pct"] == pytest.approx(70.0)
    # A majority-class classifier finds nothing, by construction.
    assert result["majority_baseline_recall_pct"] == 0.0


# ---------------------------------------------------------------------------
# Correlation and redundancy
# ---------------------------------------------------------------------------
def test_correlation_summary_covers_every_unordered_pair() -> None:
    frame = make_frame([{"loc": float(i), "v": float(i * 2)} for i in range(12)])
    summary = correlation_summary(frame, "CRAFTED")
    n = len(FEATURES)
    assert len(summary) == n * (n - 1) // 2
    assert not (summary["feature_a"] == summary["feature_b"]).any()


def test_perfectly_monotone_pair_is_flagged() -> None:
    frame = make_frame([{"loc": float(i), "v": float(i ** 2 + 1)} for i in range(12)])
    summary = correlation_summary(frame, "CRAFTED")
    pair = summary[(summary["feature_a"] == "loc") & (summary["feature_b"] == "v")]
    assert pair["spearman_rho"].iloc[0] == pytest.approx(1.0)
    assert bool(pair["flagged_high_correlation"].iloc[0])
    assert pair["threshold"].iloc[0] == CORRELATION_THRESHOLD


def test_feature_redundancy_flags_constant_features() -> None:
    frame = make_frame([{"loc": float(i)} for i in range(8)])
    redundancy = feature_redundancy(frame, "CRAFTED").set_index("feature")
    assert not bool(redundancy.loc["loc", "is_constant"])
    assert bool(redundancy.loc["v", "is_constant"])       # left at its default
    assert bool(redundancy.loc["v", "is_near_zero_variance"])


def test_duplicate_columns_detects_identical_columns() -> None:
    frame = make_frame([{"loc": float(i), "n": float(i)} for i in range(8)])
    pairs = duplicate_columns(frame)
    assert ("loc", "n") in pairs or ("n", "loc") in pairs


# ---------------------------------------------------------------------------
# Integrity checks
# ---------------------------------------------------------------------------
def test_halstead_identity_detects_and_characterises_violations() -> None:
    frame = make_frame([
        {"n": 10.0, "total_Op": 6.0, "total_Opnd": 4.0},   # consistent
        {"n": 10.0, "total_Op": 6.0, "total_Opnd": 3.0},   # +1
        {"n": 10.0, "total_Op": 6.0, "total_Opnd": 54.0},  # -50
    ])
    result = halstead_identity_analysis(frame, "CRAFTED")
    assert result["n_violations"] == 2
    assert result["n_positive_discrepancy"] == 1
    assert result["n_negative_discrepancy"] == 1
    assert result["abs_discrepancy_max"] == pytest.approx(50.0)
    assert result["n_violations_abs_le_1"] == 1


def test_halstead_identity_reports_zero_when_consistent() -> None:
    frame = make_frame([{"n": 2.0, "total_Op": 1.0, "total_Opnd": 1.0}] * 4)
    result = halstead_identity_analysis(frame, "CRAFTED")
    assert result["n_violations"] == 0
    assert result["pct_violations"] == 0.0


def test_zero_loc_analysis_profiles_the_affected_rows() -> None:
    frame = make_frame([
        {"loc": 0.0, "lOCode": 0.0, TARGET_COLUMN: 0},
        {"loc": 0.0, "lOCode": 0.0, TARGET_COLUMN: 0},
        {"loc": 12.0, TARGET_COLUMN: 1},
    ])
    result = zero_loc_analysis(frame, "CRAFTED")
    assert result["n_loc_zero"] == 2
    assert result["defect_pct_among_loc_zero"] == 0.0
    assert result["n_some_metric_nonzero"] == 2      # other metrics default to 1.0


def test_zero_loc_analysis_handles_datasets_without_the_problem() -> None:
    frame = make_frame([{"loc": 5.0}, {"loc": 9.0}])
    result = zero_loc_analysis(frame, "CRAFTED")
    assert result["n_loc_zero"] == 0
    assert "defect_pct_among_loc_zero" not in result


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------
def test_missing_value_analysis_reports_row_level_pattern() -> None:
    frame = make_frame([{"loc": 1.0}, {"loc": 2.0}, {"loc": 3.0}])
    frame.loc[1, ["uniq_Op", "total_Op"]] = np.nan
    missing = missing_value_analysis(frame, "CRAFTED")
    assert len(missing) == 1
    assert missing.iloc[0]["n_missing"] == 2
    assert missing.iloc[0]["missing_features"] == "total_Op, uniq_Op"


def test_missing_value_analysis_is_empty_for_complete_data() -> None:
    frame = make_frame([{"loc": 1.0}, {"loc": 2.0}])
    assert missing_value_analysis(frame, "CRAFTED").empty


# ---------------------------------------------------------------------------
# Raw vs cleaned
# ---------------------------------------------------------------------------
def test_raw_vs_cleaned_quantifies_the_difference() -> None:
    raw = make_frame([{"loc": 1.0, TARGET_COLUMN: 0}] * 8
                     + [{"loc": 2.0, TARGET_COLUMN: 1}] * 2)
    cleaned = make_frame([{"loc": 1.0, TARGET_COLUMN: 0}] * 3
                         + [{"loc": 2.0, TARGET_COLUMN: 1}] * 2)
    result = raw_vs_cleaned(raw, cleaned, "CRAFTED")
    assert result["raw_rows"] == 10
    assert result["clean_rows"] == 5
    assert result["pct_rows_removed"] == pytest.approx(50.0)
    assert result["raw_defect_pct"] == pytest.approx(20.0)
    assert result["clean_defect_pct"] == pytest.approx(40.0)
    assert result["defect_pct_change"] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# The non-destructiveness guarantee
# ---------------------------------------------------------------------------
ANALYSERS = [
    dataset_overview, feature_summary, skewness_outliers, duplicate_analysis,
    conflict_detail, class_balance, correlation_summary, feature_redundancy,
    halstead_identity_analysis, zero_loc_analysis, missing_value_analysis,
    near_duplicate_analysis,
]


@pytest.mark.parametrize("analyser", ANALYSERS, ids=[f.__name__ for f in ANALYSERS])
def test_analysis_functions_do_not_modify_their_input(analyser, crafted) -> None:
    """Phase 3 observes; it must not alter the frame it was handed."""
    before = crafted.copy(deep=True)
    analyser(crafted, "CRAFTED")
    pd.testing.assert_frame_equal(crafted, before)


@pytest.mark.requires_data
def test_eda_leaves_the_frozen_raw_files_untouched() -> None:
    """End-to-end: run the analyses over real data, then re-verify checksums."""
    from sdp.datasets import verify_manifest

    for spec in PRIMARY_DATASETS:
        df = load_dataset(spec)
        dataset_overview(df, spec.name)
        duplicate_analysis(df, spec.name)
        halstead_identity_analysis(df, spec.name)

    assert all(verify_manifest().values()), "a raw file changed during analysis"


@pytest.mark.requires_data
def test_real_datasets_reproduce_the_reported_duplicate_counts() -> None:
    """Guards the headline Phase 3 numbers against silent drift.

    These are the figures quoted in reports/eda/phase3_eda_report.md. If a change
    to the loader or the analysis alters them, that must be a deliberate,
    visible change - not something discovered after the report is written.
    """
    expected = {
        # dataset: (rows, exact duplicates, conflict groups, conflict rows)
        "CM1": (505, 49, 1, 2),
        "JM1": (10885, 1973, 88, 889),
        "KC1": (2109, 897, 20, 253),
        "KC2": (522, 147, 6, 118),
        "PC1": (1109, 155, 6, 13),
    }
    for name, (rows, dupes, groups, conflict_rows) in expected.items():
        result = duplicate_analysis(load_dataset(name), name)
        assert result["n_rows"] == rows, name
        assert result["n_exact_duplicate_rows"] == dupes, name
        assert result["n_conflict_groups"] == groups, name
        assert result["n_conflict_rows"] == conflict_rows, name
