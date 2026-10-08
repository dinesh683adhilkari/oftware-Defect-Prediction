"""Tests for the prediction service (app/backend).

Two things these guard. First, the request contract: the fitted pipelines were
trained on exactly 21 metrics in one order, so anything merely *close* to that
must be refused rather than scored. Second, the research firewall: the service
loads frozen artefacts and predicts, and must never fit, tune, or read a sealed
test partition.

Every metric value here is **synthetic**. No row of any dataset — training or
sealed test — is used.
"""

from __future__ import annotations

import math
import warnings

import pytest
from fastapi.testclient import TestClient

from app.backend import config
from app.backend.main import app
from app.backend.predictor import LABELS, load_pipeline, predict

warnings.filterwarnings("ignore", category=DeprecationWarning)

FEATURES = list(config.FEATURES)

#: A plausible mid-sized module, invented for these tests.
SYNTHETIC = dict(zip(FEATURES, [
    45, 7, 1, 5, 180, 950.5, 0.08, 12.5, 76.2, 11880.0, 0.32, 660.0,
    38, 4, 6, 1, 14, 22, 100, 80, 13], strict=True))


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as ready:
        yield ready


def body(dataset="CM1", metrics=None):
    return {"dataset": dataset,
            "metrics": dict(SYNTHETIC if metrics is None else metrics)}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["models_loadable"] is True
    assert payload["model_family"] == "random_forest"
    assert payload["n_features"] == 21
    assert sorted(payload["datasets_available"]) == ["CM1", "JM1", "KC1",
                                                     "KC2", "PC1"]


def test_model_info(client):
    payload = client.get("/api/model-info").json()
    assert payload["model_family"] == "random_forest"
    assert payload["decision"] == 15
    assert payload["phase"] == 11
    assert payload["feature_config"] == "all_21_features"
    assert payload["duplicate_policy"] == "primary_all_rows"
    assert payload["balancing"] == "none"
    assert payload["seed"] == 42
    assert payload["n_features"] == 21

    # The feature catalogue is the canonical order, with meanings preserved.
    names = [f["name"] for f in payload["features"]]
    assert names == FEATURES
    assert [f["position"] for f in payload["features"]] == list(range(21))
    assert all(f["description"] for f in payload["features"])

    assert len(payload["datasets"]) == 5
    for entry in payload["datasets"]:
        assert entry["threshold_policy"] == "mcc_max"
        assert entry["threshold_source"] == "training_inner_oof"
        assert 0.0 < entry["threshold"] < 1.0
        assert entry["n_train"] > 0


def test_model_info_thresholds_match_the_frozen_table(client):
    """The service must report the thresholds the research actually fitted."""
    frozen = config.thresholds()
    for entry in client.get("/api/model-info").json()["datasets"]:
        expected = frozen[entry["dataset"]]["primary_threshold"]
        assert entry["threshold"] == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def test_a_valid_request_is_scored(client):
    response = client.post("/api/predict-metrics", json=body())
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset"] == "CM1"
    assert payload["model"] == "random_forest"
    assert payload["prediction"] in (0, 1)
    assert payload["label"] == LABELS[payload["prediction"]]
    assert 0.0 <= payload["score"] <= 1.0
    assert payload["threshold"] == pytest.approx(
        config.primary_threshold("CM1"), abs=1e-12)
    assert payload["metrics"] == {k: float(v) for k, v in SYNTHETIC.items()}


@pytest.mark.parametrize("dataset", ["CM1", "JM1", "KC1", "KC2", "PC1"])
def test_every_dataset_loads_its_final_model(client, dataset):
    response = client.post("/api/predict-metrics", json=body(dataset))
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset"] == dataset
    assert payload["threshold"] == pytest.approx(
        config.primary_threshold(dataset), abs=1e-12)
    # Each dataset carries its own fitted pipeline, not a shared one.
    assert load_pipeline(dataset) is not None


def test_the_decision_rule_matches_the_reported_score_and_threshold(client):
    """prediction must be exactly score >= threshold, not an internal 0.5."""
    for dataset in config.datasets():
        payload = client.post("/api/predict-metrics",
                              json=body(dataset)).json()
        assert payload["prediction"] == int(
            payload["score"] >= payload["threshold"])


def test_metric_order_does_not_change_the_result(client):
    """Columns are matched by name, so a reordered request is still correct."""
    straight = client.post("/api/predict-metrics", json=body()).json()
    shuffled = dict(reversed(list(SYNTHETIC.items())))
    reordered = client.post("/api/predict-metrics",
                            json=body(metrics=shuffled)).json()
    assert reordered["score"] == pytest.approx(straight["score"], abs=1e-12)
    assert reordered["prediction"] == straight["prediction"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_a_missing_feature_is_rejected(client):
    incomplete = {k: v for k, v in SYNTHETIC.items() if k != "branchCount"}
    response = client.post("/api/predict-metrics",
                           json=body(metrics=incomplete))
    assert response.status_code == 422
    assert "branchCount" in str(response.json())


def test_an_unknown_feature_is_rejected(client):
    extra = {**SYNTHETIC, "cyclomatic_density": 1.0}
    response = client.post("/api/predict-metrics", json=body(metrics=extra))
    assert response.status_code == 422
    assert "cyclomatic_density" in str(response.json())


@pytest.mark.parametrize("bad", ["not-a-number", None, [1], {"v": 1}, True])
def test_a_non_numeric_value_is_rejected(client, bad):
    metrics = {**SYNTHETIC, "loc": bad}
    response = client.post("/api/predict-metrics", json=body(metrics=metrics))
    assert response.status_code == 422


def test_nan_is_rejected(client):
    """NaN cannot survive JSON, so it is submitted the way a client would."""
    import json

    # allow_nan=True emits the non-standard `NaN` token a careless client
    # would send; the default encoder refuses to produce it at all.
    payload = json.dumps({"dataset": "CM1",
                          "metrics": {**SYNTHETIC, "loc": float("nan")}},
                         allow_nan=True)
    response = client.post("/api/predict-metrics", content=payload,
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422

    # And directly through the validator, where the value is a real float.
    from app.backend.schemas import MetricsRequest

    with pytest.raises(Exception, match="NaN"):
        MetricsRequest(dataset="CM1",
                       metrics={**SYNTHETIC, "loc": float("nan")})


def test_infinite_values_are_rejected(client):
    import json

    from app.backend.schemas import MetricsRequest

    for value in (float("inf"), float("-inf")):
        payload = json.dumps({"dataset": "CM1",
                              "metrics": {**SYNTHETIC, "e": value}},
                             allow_nan=True)
        response = client.post("/api/predict-metrics", content=payload,
                               headers={"Content-Type": "application/json"})
        assert response.status_code == 422
        with pytest.raises(Exception, match="infinite"):
            MetricsRequest(dataset="CM1", metrics={**SYNTHETIC, "e": value})


@pytest.mark.parametrize("dataset", ["MC1", "cm1", "", "CM1 ", "PC5"])
def test_an_invalid_dataset_is_rejected(client, dataset):
    response = client.post("/api/predict-metrics", json=body(dataset))
    assert response.status_code == 422


def test_an_empty_metrics_object_is_rejected(client):
    response = client.post("/api/predict-metrics", json=body(metrics={}))
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Research firewall
# ---------------------------------------------------------------------------
def test_prediction_does_not_fit_or_retrain(monkeypatch):
    """The strongest form: make fitting raise, then predict successfully.

    If any code path called fit, fit_transform or partial_fit on the pipeline
    or on its estimator, this would fail rather than quietly returning a model
    that is no longer the one the study validated.
    """
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline as SkPipeline

    def explode(*args, **kwargs):
        raise AssertionError("the service attempted to fit a frozen model")

    for owner in (SkPipeline, ImbPipeline, RandomForestClassifier,
                  SimpleImputer):
        for method in ("fit", "fit_transform", "partial_fit"):
            if hasattr(owner, method):
                monkeypatch.setattr(owner, method, explode, raising=False)

    result = predict("CM1", SYNTHETIC)
    assert result["prediction"] in (0, 1)
    assert math.isfinite(result["score"])


def test_no_backend_module_references_the_sealed_test_partition():
    import re
    from pathlib import Path

    for name in ("config.py", "schemas.py", "predictor.py", "main.py",
                 "metrics/__init__.py", "services/__init__.py"):
        text = (Path("app/backend") / name).read_text(encoding="utf-8")
        for forbidden in ("X_test", "y_test", "evaluate_on_test"):
            hits = [line for line in text.splitlines()
                    if re.search(rf"(?<![\w.]){forbidden}\b", line)
                    and not line.lstrip().startswith("#")]
            assert not hits, f"{name} references {forbidden}: {hits[:1]}"


def test_no_backend_module_imports_a_training_entry_point():
    import re
    from pathlib import Path

    forbidden = ("GridSearchCV", "RandomizedSearchCV", "cross_val_score",
                 "cross_validate", "fit_source_model", "nested_cross_validate",
                 "nested_tuned_cross_validate", "search_within_fold")
    for name in ("config.py", "schemas.py", "predictor.py", "main.py"):
        text = (Path("app/backend") / name).read_text(encoding="utf-8")
        for symbol in forbidden:
            assert not re.search(rf"(?<![\w.]){symbol}\b", text), (
                f"{name} references the training entry point {symbol}")


def test_the_service_reads_thresholds_rather_than_hard_coding_them():
    """A retyped threshold would drift from the research without warning."""
    from pathlib import Path

    text = Path("app/backend/config.py").read_text(encoding="utf-8")
    for literal in ("0.27816425825770086", "0.3227625692839885",
                    "0.25613576952808703", "0.5499110236661225",
                    "0.4312206971576411"):
        assert literal not in text, (
            f"threshold {literal} is hard-coded; it must be read from "
            "final_thresholds.csv")


def test_the_feature_contract_comes_from_the_research_package():
    from sdp.datasets import CANONICAL_FEATURES

    assert config.FEATURES == tuple(CANONICAL_FEATURES)
    assert config.N_FEATURES == 21


def test_the_loaded_artefact_expects_the_canonical_feature_order():
    """The artefact's own record is the authority, not a list typed here."""
    for dataset in config.datasets():
        first = load_pipeline(dataset).steps[0][1]
        assert list(first.feature_names_in_) == FEATURES
        assert int(first.n_features_in_) == 21


def test_an_artefact_with_a_different_feature_contract_is_refused(monkeypatch):
    from app.backend import predictor

    class Wrong:
        n_features_in_ = 15
        feature_names_in_ = None

    class FakePipeline:
        steps = [("impute", Wrong())]

    with pytest.raises(config.ArtefactError, match="expects 15 features"):
        predictor._assert_feature_contract(FakePipeline(), "fake.joblib")
