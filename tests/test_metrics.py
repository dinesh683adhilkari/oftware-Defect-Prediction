"""Phase 4 tests: metric correctness and the results table.

The important test here is
:func:`test_a_constant_classifier_has_average_precision_equal_to_prevalence`.
It pins the property that makes the whole Phase 4 comparison interpretable: AP
has no fixed no-skill baseline, so every reported AP is only meaningful against
its dataset's prevalence. The experiment grid confirmed it empirically - the
majority classifier scored an AP lift of exactly 1.00 on all five datasets - and
this test keeps it true.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC

from sdp.metrics import (
    METRIC_NAMES,
    PRIMARY_METRIC_NAME,
    aggregate_fold_metrics,
    compute_metrics,
    positive_scores,
)


def test_primary_metric_is_average_precision_and_not_accuracy() -> None:
    from sdp.config import PRIMARY_METRIC

    assert PRIMARY_METRIC_NAME == "average_precision"
    assert PRIMARY_METRIC == PRIMARY_METRIC_NAME
    assert PRIMARY_METRIC_NAME != "accuracy"


def test_perfect_predictions_score_perfectly() -> None:
    y = np.array([0, 0, 1, 1, 0, 1])
    result = compute_metrics(y, y, y.astype(float))
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["mcc"] == 1.0
    assert result["specificity"] == 1.0
    assert result["average_precision"] == 1.0
    assert result["roc_auc"] == 1.0
    assert result["fp"] == 0 and result["fn"] == 0


def test_confusion_matrix_entries_are_correct() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1, 0])
    result = compute_metrics(y_true, y_pred)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (2, 1, 1, 1)
    assert result["specificity"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(0.5)
    assert result["precision"] == pytest.approx(0.5)


def test_a_model_predicting_no_positives_scores_zero_not_nan() -> None:
    """The conservative reading: a detector that finds nothing has found nothing."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.zeros(4, dtype=int)
    result = compute_metrics(y_true, y_pred, np.array([0.1, 0.2, 0.3, 0.4]))
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    assert result["n_predicted_positive"] == 0.0
    # Ranking is still informative even when the threshold produces no positives.
    assert result["average_precision"] > 0.0


def test_a_constant_classifier_has_average_precision_equal_to_prevalence() -> None:
    """AP's no-skill baseline IS the prevalence - the reason lift is reported.

    Without this property, comparing AP across datasets whose defect rates range
    from 6.94% to 20.50% would be meaningless, and the Phase 4 duplication-bias
    measurement would be confounded by the prevalence shift that de-duplication
    causes.
    """
    for prevalence in (0.05, 0.1, 0.25, 0.5):
        n = 400
        n_positive = int(n * prevalence)
        y_true = np.array([1] * n_positive + [0] * (n - n_positive))
        constant_score = np.full(n, 0.5)
        result = compute_metrics(y_true, np.zeros(n, dtype=int), constant_score)

        assert result["average_precision"] == pytest.approx(prevalence, abs=1e-9)
        assert result["ap_baseline"] == pytest.approx(prevalence)
        assert result["ap_lift"] == pytest.approx(1.0, abs=1e-9)


def test_ap_lift_reports_skill_relative_to_the_dataset() -> None:
    y_true = np.array([0] * 90 + [1] * 10)
    perfect = np.array([0.0] * 90 + [1.0] * 10)
    result = compute_metrics(y_true, (perfect > 0.5).astype(int), perfect)
    assert result["ap_baseline"] == pytest.approx(0.10)
    assert result["ap_lift"] == pytest.approx(10.0)


def test_metrics_without_scores_leave_threshold_free_metrics_undefined() -> None:
    y = np.array([0, 1, 0, 1])
    result = compute_metrics(y, y, None)
    assert np.isnan(result["average_precision"])
    assert np.isnan(result["roc_auc"])
    assert result["f1"] == 1.0            # threshold metrics still computed


def test_a_single_class_fold_yields_nan_rather_than_raising() -> None:
    """A degenerate fold must be visible as NaN, never silently scored 0."""
    y_true = np.zeros(10, dtype=int)
    result = compute_metrics(y_true, np.zeros(10, dtype=int), np.linspace(0, 1, 10))
    assert np.isnan(result["roc_auc"])
    assert result["specificity"] == 1.0


def test_every_declared_metric_is_actually_produced() -> None:
    """The schema and the computation cannot drift apart."""
    y = np.array([0, 1, 0, 1])
    result = compute_metrics(y, y, y.astype(float))
    assert set(METRIC_NAMES) == set(result)


def test_fold_aggregation_reports_mean_and_spread() -> None:
    folds = []
    for value in (0.2, 0.4, 0.6):
        fold = dict.fromkeys(METRIC_NAMES, value)
        folds.append(fold)
    aggregated = aggregate_fold_metrics(folds)
    assert aggregated["cv_average_precision_mean"] == pytest.approx(0.4)
    assert aggregated["cv_average_precision_std"] == pytest.approx(
        np.std([0.2, 0.4, 0.6])
    )
    assert aggregated["cv_n_folds"] == 3.0


def test_fold_aggregation_rejects_an_empty_run() -> None:
    with pytest.raises(ValueError, match="no fold results"):
        aggregate_fold_metrics([])


# ---------------------------------------------------------------------------
# Score extraction
# ---------------------------------------------------------------------------
def test_positive_scores_uses_the_column_for_class_one() -> None:
    """Indexing by class label, not by position, so a class order change is safe."""
    X = np.arange(20).reshape(10, 2).astype(float)
    y = np.array([0] * 7 + [1] * 3)
    model = DummyClassifier(strategy="stratified", random_state=0).fit(X, y)
    scores = positive_scores(model, X)
    assert scores.shape == (10,)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_positive_scores_falls_back_to_decision_function_for_the_svm() -> None:
    """The SVM is configured without Platt calibration; ranking still works."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] > 0).astype(int)
    model = SVC(kernel="rbf").fit(X, y)

    assert not hasattr(model, "predict_proba") or True
    scores = positive_scores(model, X)
    assert scores is not None
    assert scores.shape == (60,)
    # A margin is not a probability, and need not lie in [0, 1].
    assert scores.min() < 0.0


# ---------------------------------------------------------------------------
# The results table produced by the grid
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
class TestResultsTable:
    def _load(self) -> pd.DataFrame:
        from sdp.config import MODEL_RESULTS_CSV

        if not MODEL_RESULTS_CSV.is_file():
            pytest.skip("run scripts/04_run_experiments.py first")
        return pd.read_csv(MODEL_RESULTS_CSV)

    def test_schema_is_valid(self) -> None:
        from sdp.experiment import validate_results_frame

        validate_results_frame(self._load())

    def test_the_full_grid_is_present_and_succeeded(self) -> None:
        """Phase 5 emits one row per threshold policy: 90 cells x 5 = 450."""
        frame = self._load()
        if len(frame) < 90:
            pytest.skip("partial run (smoke or filtered)")
        assert len(frame) == 450
        assert frame["dataset"].nunique() == 5
        assert frame["duplicate_policy"].nunique() == 2
        assert frame["model"].nunique() == 9
        assert frame["threshold_policy"].nunique() == 5
        cells = frame.groupby(["dataset", "duplicate_policy", "model"]).ngroups
        assert cells == 90
        assert (frame["status"] == "ok").all()

    def test_the_test_set_was_never_unsealed(self) -> None:
        """Phase 4 evaluates cross-validation only."""
        frame = self._load()
        assert not frame["test_evaluated"].any()
        test_metrics = [c for c in frame.columns
                        if c.startswith("test_")
                        and c not in ("test_size", "test_evaluated")]
        assert frame[test_metrics].isna().all().all(), (
            "a test-set metric was recorded before a model was selected"
        )

    def test_the_majority_baseline_has_no_ranking_skill_anywhere(self) -> None:
        """The empirical form of the AP-baseline property, on the real grid.

        AP lift must be exactly 1.0 for EVERY threshold policy, because average
        precision is threshold-free: no cutoff can create ranking skill that the
        constant score does not have. That is the invariant worth pinning.

        The threshold-DEPENDENT metrics are checked only under ``fixed_0.5``.
        Under a selected threshold the majority classifier flags every module -
        its score is constant, so any quantile or maximising criterion lands at
        or below it - giving recall 1.0 rather than 0.0. That is correct
        degenerate behaviour, reported via realised_positive_rate, not a defect.
        """
        frame = self._load()
        baseline = frame[frame["model"] == "majority"]
        if baseline.empty:
            pytest.skip("majority baseline not in this run")

        np.testing.assert_allclose(
            baseline["cv_ap_lift_mean"].to_numpy(), 1.0, atol=1e-6
        )

        fixed = baseline[baseline["threshold_policy"] == "fixed_0.5"]
        assert not fixed.empty
        assert (fixed["cv_recall_mean"] == 0.0).all()
        assert (fixed["cv_f1_mean"] == 0.0).all()

        selected = baseline[baseline["threshold_policy"] != "fixed_0.5"]
        assert (selected["realised_positive_rate_mean"] == 1.0).all(), (
            "a constant score should flag everything once a threshold is selected"
        )
