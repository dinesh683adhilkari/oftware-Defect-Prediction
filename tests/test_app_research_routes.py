"""Tests for the read-only reporting routes (app/backend/research.py).

These routes publish frozen research results to the front end. Two things they
must guarantee. First, fidelity: what the endpoint returns has to be what the
artefact records, to full precision, with absent values absent rather than
zeroed. Second, the research firewall: a reporting route must not recompute a
result, re-evaluate a partition, or write anything.

No model is fitted here and no sealed test partition is opened. The Phase 11
test figures are *read* from `final_test_results.csv`, which is the recorded
outcome of the single evaluation the study already performed.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.backend import config
from app.backend.main import app

warnings.filterwarnings("ignore", category=DeprecationWarning)

FINAL_DIR = config.FINAL_DIR


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as ready:
        yield ready


# ---------------------------------------------------------------------------
# /api/final-results
# ---------------------------------------------------------------------------
def test_final_results_matches_the_frozen_csv_row_for_row(client):
    """Fidelity, not approximation: every published figure equals the artefact."""
    frame = pd.read_csv(FINAL_DIR / "final_test_results.csv")
    payload = client.get("/api/final-results").json()

    assert len(payload["datasets"]) == len(frame)
    by_name = {row["dataset"]: row for row in payload["datasets"]}

    for record in frame.to_dict("records"):
        served = by_name[record["dataset"]]
        assert served["metrics"]["average_precision"] == pytest.approx(
            record["test_average_precision"], abs=1e-12)
        assert served["metrics"]["roc_auc"] == pytest.approx(
            record["test_roc_auc"], abs=1e-12)
        assert served["metrics"]["mcc"] == pytest.approx(
            record["test_mcc"], abs=1e-12)
        assert served["threshold_value"] == pytest.approx(
            record["threshold_value"], abs=1e-12)
        assert served["n_test"] == int(record["n_test"])
        assert served["confusion"]["tp"] == int(record["test_tp"])
        assert served["confusion"]["fn"] == int(record["test_fn"])


def test_final_results_declares_that_it_did_not_recompute(client):
    payload = client.get("/api/final-results").json()
    assert payload["evaluation"] == "final_held_out_test"
    assert payload["recomputed"] is False


def test_final_results_carries_the_design_fingerprint(client):
    manifest = json.loads(
        (FINAL_DIR / "final_model_manifest.json").read_text(encoding="utf-8"))
    payload = client.get("/api/final-results").json()
    assert payload["design_fingerprint"] == manifest["decision15_design_sha256"]
    assert payload["seed"] == manifest["seed"]


def test_every_operating_point_has_exactly_one_primary(client):
    """The primary policy was fixed before the test set opened."""
    for row in client.get("/api/final-results").json()["datasets"]:
        primaries = [point for point in row["operating_points"] if point["is_primary"]]
        assert len(primaries) == 1, row["dataset"]
        assert primaries[0]["policy"] == row["threshold_policy"]
        assert primaries[0]["threshold"] == pytest.approx(
            row["threshold_value"], abs=1e-12)


def test_the_threshold_served_matches_the_prediction_endpoint(client):
    """A reader must not see one threshold while predictions use another."""
    for row in client.get("/api/final-results").json()["datasets"]:
        assert row["threshold_value"] == pytest.approx(
            config.primary_threshold(row["dataset"]), abs=1e-12)


# ---------------------------------------------------------------------------
# /api/global-selection
# ---------------------------------------------------------------------------
def test_global_selection_matches_the_frozen_csv(client):
    frame = pd.read_csv(FINAL_DIR / "global_selection_results.csv")
    payload = client.get("/api/global-selection").json()

    assert len(payload["candidates"]) == len(frame)
    served = {row["model"]: row for row in payload["candidates"]}
    for record in frame.to_dict("records"):
        assert served[record["model"]]["pooled_average_precision"] == pytest.approx(
            record["pooled_oof_average_precision"], abs=1e-12)


def test_exactly_one_candidate_is_marked_selected(client):
    payload = client.get("/api/global-selection").json()
    chosen = [row for row in payload["candidates"] if row["is_selected"]]
    assert len(chosen) == 1
    assert chosen[0]["model"] == config.model_family()
    assert payload["selected_model_family"] == config.model_family()


def test_the_selected_family_has_the_best_pooled_score(client):
    """Guards against publishing a selection the evidence does not support."""
    candidates = client.get("/api/global-selection").json()["candidates"]
    best = max(candidates, key=lambda row: row["pooled_average_precision"])
    assert best["is_selected"] is True


def test_selection_metric_is_the_pooled_out_of_fold_one(client):
    payload = client.get("/api/global-selection").json()
    assert payload["selection_metric"] == "pooled_oof_average_precision"
    assert payload["selection_unit"] == "global_model_family"


# ---------------------------------------------------------------------------
# /api/explainability
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dataset", ["CM1", "JM1", "KC1", "KC2", "PC1"])
def test_explainability_returns_all_21_features_ranked(client, dataset):
    payload = client.get(f"/api/explainability/{dataset}").json()
    assert payload["dataset"] == dataset
    assert payload["model"] == config.model_family()
    assert len(payload["features"]) == config.N_FEATURES

    names = {feature["name"] for feature in payload["features"]}
    assert names == set(config.FEATURES)

    ranks = [feature["rank"] for feature in payload["features"]]
    assert ranks == list(range(1, 22))
    magnitudes = [feature["mean_abs_shap"] for feature in payload["features"]]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert all(value >= 0 for value in magnitudes)


def test_explainability_declares_it_is_training_partition_not_test(client):
    """The UI relies on this field to avoid mislabelling the attributions."""
    for dataset in config.datasets():
        payload = client.get(f"/api/explainability/{dataset}").json()
        assert payload["computed_on"] == "training_partition"
        assert payload["test_evaluated"] is False
        assert payload["phase"] == 10


def test_explainability_mean_abs_shap_matches_the_npz(client):
    import numpy as np

    path = (config.PROJECT_ROOT / "experiments" / "explainability"
            / f"CM1__primary_all_rows__{config.model_family()}.npz")
    with np.load(path, allow_pickle=True) as archive:
        expected = np.abs(archive["shap_values"]).mean(axis=0)
        names = [str(name) for name in archive["feature_names"]]

    served = {feature["name"]: feature["mean_abs_shap"]
              for feature in client.get("/api/explainability/CM1").json()["features"]}
    for name, value in zip(names, expected, strict=True):
        assert served[name] == pytest.approx(float(value), abs=1e-12)


def test_an_unknown_dataset_is_refused(client):
    response = client.get("/api/explainability/MC1")
    assert response.status_code == 404
    assert "MC1" in response.json()["detail"]


def test_an_unknown_duplicate_policy_is_refused(client):
    response = client.get("/api/explainability/CM1?duplicate_policy=not_a_policy")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Research firewall
# ---------------------------------------------------------------------------
def test_the_reporting_routes_do_not_fit_anything(monkeypatch, client):
    """Make fitting raise, then serve every reporting route successfully."""
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline as SkPipeline

    def explode(*args, **kwargs):
        raise AssertionError("a reporting route attempted to fit a model")

    for owner in (SkPipeline, ImbPipeline, RandomForestClassifier):
        for method in ("fit", "fit_transform", "partial_fit"):
            if hasattr(owner, method):
                monkeypatch.setattr(owner, method, explode, raising=False)

    for url in ("/api/final-results", "/api/global-selection",
                "/api/explainability/CM1"):
        assert client.get(url).status_code == 200


def test_research_module_does_not_reference_scoring_or_evaluation_entry_points():
    text = Path("app/backend/research.py").read_text(encoding="utf-8")
    body = text.split('"""', 2)[-1]  # exclude the module docstring's prose
    for symbol in ("average_precision_score", "matthews_corrcoef", "roc_auc_score",
                   "predict_proba", "evaluate_on_test", "make_split",
                   "GridSearchCV", "cross_val_score"):
        assert not re.search(rf"(?<![\w.]){symbol}\b", body), (
            f"research.py references {symbol}; it must read recorded results, "
            "not compute them")


def test_the_reporting_routes_never_write_to_the_research_tree(client):
    """Artefact mtimes and sizes are unchanged by serving every route."""
    watched = sorted(FINAL_DIR.glob("*.csv")) + sorted(FINAL_DIR.glob("*.json"))
    before = {path: (path.stat().st_mtime_ns, path.stat().st_size)
              for path in watched}

    for url in ("/api/final-results", "/api/global-selection",
                "/api/explainability/CM1", "/api/model-info", "/api/health"):
        client.get(url)

    after = {path: (path.stat().st_mtime_ns, path.stat().st_size)
             for path in watched}
    assert before == after


def test_prediction_semantics_are_untouched_by_the_reporting_routes(client):
    """The prediction contract still behaves exactly as Stage 1 fixed it."""
    metrics = dict(zip(config.FEATURES, [
        45, 7, 1, 5, 180, 950.5, 0.08, 12.5, 76.2, 11880.0, 0.32, 660.0,
        38, 4, 6, 1, 14, 22, 100, 80, 13], strict=True))
    response = client.post("/api/predict-metrics",
                           json={"dataset": "CM1", "metrics": metrics})
    assert response.status_code == 200
    payload = response.json()
    assert payload["prediction"] == int(payload["score"] >= payload["threshold"])
    assert payload["threshold"] == pytest.approx(
        config.primary_threshold("CM1"), abs=1e-12)
