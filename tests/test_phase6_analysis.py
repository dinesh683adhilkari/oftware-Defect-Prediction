"""Phase 6 analysis: the properties the balancing conclusions rest on.

These guard the two Phase 6 analysis scripts rather than the grid runner. The
questions they answer are: does the SMOTE audit replay the sampler the grid
actually used, is the audit's silence on most checks informative or structural,
and do the statistical tables obey Decision 10.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sdp.config import RANDOM_SEED, TABLES_DIR
from sdp.datasets import CANONICAL_FEATURES
from sdp.policy import (
    BALANCING_COMPARISONS_PER_FAMILY_PERFORMED,
    BALANCING_NONE,
    DUPLICATE_POLICY_PRIMARY,
    PRACTICAL_SIGNIFICANCE_THRESHOLD,
    class_weight_applicable,
)
from sdp.smote_audit import audit_synthetic
from sdp.splits import make_cv, make_split

FEATURES = list(CANONICAL_FEATURES)


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def smote_script():
    return _load("scripts/06_smote_feasibility_audit.py", "smote_audit_script")


@pytest.fixture(scope="module")
def stats_script():
    return _load("scripts/06_statistical_analysis.py", "phase6_stats_script")


# ---------------------------------------------------------------------------
# The SMOTE replay
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_replay_is_deterministic_so_it_reproduces_the_grids_sampler(smote_script):
    """The audit reconstructs synthetic rows the grid never saved.

    That is only legitimate if the sampler is a pure function of (fold, seed, k).
    If this ever fails, the audited rows are not the rows that were trained on
    and the feasibility numbers describe nothing.
    """
    split = make_split("KC2", DUPLICATE_POLICY_PRIMARY, seed=RANDOM_SEED)
    train_index, _ = next(iter(make_cv(seed=RANDOM_SEED).split(split.X_train,
                                                               split.y_train)))
    X_fit = split.X_train.iloc[train_index]
    y_fit = split.y_train.iloc[train_index]

    first = smote_script.replay_fold("random_forest", X_fit, y_fit)
    second = smote_script.replay_fold("random_forest", X_fit, y_fit)

    assert first[2] == second[2]
    pd.testing.assert_frame_equal(first[1], second[1])


@pytest.mark.requires_data
def test_scaled_models_are_audited_in_metric_units_not_scaler_units(smote_script):
    """A claim about branch counts is meaningless in RobustScaler units.

    svm is scaled and decision_tree is not; both audits must land on the same
    scale as the real data, so their feature ranges must be comparable.
    """
    split = make_split("CM1", DUPLICATE_POLICY_PRIMARY, seed=RANDOM_SEED)
    train_index, _ = next(iter(make_cv(seed=RANDOM_SEED).split(split.X_train,
                                                               split.y_train)))
    X_fit = split.X_train.iloc[train_index]
    y_fit = split.y_train.iloc[train_index]

    scaled_real, scaled_synth, _ = smote_script.replay_fold("svm", X_fit, y_fit)
    plain_real, _, _ = smote_script.replay_fold("decision_tree", X_fit, y_fit)

    # Inverse-transforming the real rows must recover the imputed originals.
    np.testing.assert_allclose(scaled_real[FEATURES].to_numpy(),
                               plain_real[FEATURES].to_numpy(), atol=1e-6)
    # And the synthetic rows must sit in the same range as the real ones.
    assert scaled_synth["loc"].max() <= plain_real["loc"].max() + 1e-6
    assert scaled_synth["loc"].min() >= plain_real["loc"].min() - 1e-6


def test_convex_checks_cannot_fire_so_a_zero_there_is_not_reassurance():
    """Most Group A rules, and all of Groups C and D, are convex constraints.

    SMOTE interpolates, so it cannot violate them. The report must not read
    those zeros as evidence that the synthetic modules are plausible, and this
    test pins the reason: hand-built interpolants of two valid rows stay valid.
    """
    a = dict.fromkeys(FEATURES, 10.0)
    b = dict.fromkeys(FEATURES, 40.0)
    for row in (a, b):
        row["n"] = row["total_Op"] + row["total_Opnd"]
    real = pd.DataFrame([a, b])

    midpoint = {k: (a[k] + b[k]) / 2 for k in FEATURES}
    result = audit_synthetic(real, pd.DataFrame([midpoint]))

    assert result["synth_cyclomatic_lt_1"] == 0
    assert result["synth_loc_not_positive"] == 0
    assert result["synth_negative_value"] == 0
    assert result["synth_uniq_op_exceeds_total"] == 0
    assert result["synth_outside_train_range"] == 0
    assert result["synth_below_observed_minimum_one"] == 0
    assert result["synth_halstead_length_identity"] == 0


def test_halstead_violations_can_only_be_inherited_from_real_rows():
    """The one Group A rule that does fire is an identity, not an inequality.

    Interpolating a clean row with a violating one yields an intermediate
    residual, which still counts as a violation. That is how the synthetic rate
    comes to exceed the real minority rate - a spreading effect, not a new
    defect - and the report says so.
    """
    clean = dict.fromkeys(FEATURES, 20.0)
    clean["n"] = clean["total_Op"] + clean["total_Opnd"]
    broken = dict(clean)
    broken["n"] = clean["n"] + 10.0
    real = pd.DataFrame([clean, broken])

    midpoint = {k: (clean[k] + broken[k]) / 2 for k in FEATURES}
    result = audit_synthetic(real, pd.DataFrame([midpoint]))

    assert result["synth_halstead_length_identity"] == 1
    assert result["real_halstead_length_identity"] == 1


def test_integrality_is_the_only_check_with_discriminating_power():
    """A midpoint of two integer rows an odd distance apart is fractional."""
    a = dict.fromkeys(FEATURES, 10.0)
    b = dict.fromkeys(FEATURES, 11.0)
    for row in (a, b):
        row["n"] = row["total_Op"] + row["total_Opnd"]
    real = pd.DataFrame([a, b])
    midpoint = pd.DataFrame([{k: (a[k] + b[k]) / 2 for k in FEATURES}])

    result = audit_synthetic(real, midpoint)
    assert result["synth_fractional_strict_integer"] == 1
    assert result["real_fractional_strict_integer"] == 0


# ---------------------------------------------------------------------------
# The statistical tables
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_effects_table_covers_the_full_360_cell_design(stats_script):
    path = TABLES_DIR / "phase6_strategy_effects.csv"
    if not path.is_file():
        pytest.skip("Phase 6 analysis has not been run")
    effects = pd.read_csv(path)

    assert len(effects) == 360
    assert int((effects["status"] == "ok").sum()) == 340
    assert int((effects["status"] == "not_applicable").sum()) == 20
    # The 20 gaps are exactly class_weight on the two models it cannot express.
    missing = effects[effects["status"] == "not_applicable"]
    assert set(missing["balancing"]) == {"class_weight"}
    assert not any(class_weight_applicable(m) for m in missing["model"])


@pytest.mark.requires_data
def test_the_reference_strategy_has_no_effect_against_itself(stats_script):
    path = TABLES_DIR / "phase6_strategy_effects.csv"
    if not path.is_file():
        pytest.skip("Phase 6 analysis has not been run")
    effects = pd.read_csv(path)
    baseline = effects[effects["balancing"] == BALANCING_NONE]
    assert np.allclose(baseline["delta_ap"].to_numpy(), 0.0)


@pytest.mark.requires_data
def test_holm_is_applied_within_dataset_x_policy_families_only():
    path = TABLES_DIR / "phase6_statistical_comparisons.csv"
    if not path.is_file():
        pytest.skip("Phase 6 analysis has not been run")
    contrasts = pd.read_csv(path)

    assert len(contrasts) == 250
    assert contrasts["family"].nunique() == 10
    counts = contrasts.groupby("family").size()
    assert set(counts) == {BALANCING_COMPARISONS_PER_FAMILY_PERFORMED}

    # Holm never reduces a p-value, and within a family the adjustment must be
    # monotone in the raw value.
    assert (contrasts["p_cluster_holm"] >= contrasts["p_cluster_raw"] - 1e-12).all()
    for _, group in contrasts.groupby("family"):
        ordered = group.sort_values("p_cluster_raw")
        assert (ordered["p_cluster_holm"].diff().dropna() >= -1e-12).all()


@pytest.mark.requires_data
def test_no_practical_significance_threshold_leaked_into_the_tables():
    """Decision 9 left this at None because no literature value was found."""
    assert PRACTICAL_SIGNIFICANCE_THRESHOLD is None
    path = TABLES_DIR / "phase6_statistical_comparisons.csv"
    if not path.is_file():
        pytest.skip("Phase 6 analysis has not been run")
    columns = pd.read_csv(path, nrows=0).columns
    assert not any("practical" in c.lower() for c in columns)


@pytest.mark.requires_data
def test_lift_is_the_ap_effect_rescaled_by_a_fixed_prevalence():
    """Within a family the rows are identical across strategies.

    So prevalence is constant and delta-lift = delta-AP / prevalence exactly.
    The lift interval is a change of units, not a second piece of evidence, and
    this pins that it was not bootstrapped separately.
    """
    path = TABLES_DIR / "phase6_statistical_comparisons.csv"
    if not path.is_file():
        pytest.skip("Phase 6 analysis has not been run")
    contrasts = pd.read_csv(path)
    np.testing.assert_allclose(
        contrasts["delta_ap_lift"].to_numpy(),
        (contrasts["delta_ap"] / contrasts["prevalence"]).to_numpy(), atol=1e-12)
    # One prevalence per family, not one per contrast.
    assert (contrasts.groupby("family")["prevalence"].nunique() == 1).all()


@pytest.mark.requires_data
def test_every_contrast_is_paired_against_none_on_equal_sized_samples():
    path = TABLES_DIR / "phase6_statistical_comparisons.csv"
    if not path.is_file():
        pytest.skip("Phase 6 analysis has not been run")
    contrasts = pd.read_csv(path)

    assert set(contrasts["reference"]) == {BALANCING_NONE}
    assert (contrasts["n_resamples"] == 2000).all()
    # Clusters are feature-identical groups, so there can never be more of them
    # than there are modules.
    assert (contrasts["n_clusters"] <= contrasts["n_modules"]).all()
    # Every cell in a family sees the same modules.
    assert (contrasts.groupby("family")["n_modules"].nunique() == 1).all()


@pytest.mark.requires_data
def test_all_five_figures_were_produced():
    names = ["phase6_delta_ap_by_strategy", "phase6_delta_ap_by_model",
             "phase6_delta_ap_by_dataset", "phase6_confidence_intervals",
             "phase6_primary_vs_sensitivity"]
    missing = [n for n in names
               if not Path(f"reports/figures/{n}.png").is_file()]
    if missing and not Path("reports/figures/phase6_delta_ap_by_model.png").is_file():
        pytest.skip("Phase 6 analysis has not been run")
    assert not missing
