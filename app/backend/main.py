"""FastAPI application serving the frozen Phase 11 defect-prediction models.

Three endpoints at this stage:

    GET  /api/health          is the service up and are the models loadable
    GET  /api/model-info      what was selected, how, and with what thresholds
    POST /api/predict-metrics score one module's 21 metrics

plus the read-only reporting routes in `app.backend.research`, which publish the
frozen Phase 10/11 results the front end displays:

    GET  /api/final-results         Phase 11 held-out evaluation, as recorded
    GET  /api/global-selection      the pooled OOF family comparison
    GET  /api/explainability/{ds}   Phase 10 global SHAP importance

Source-code metric extraction is not implemented yet; `app.backend.metrics`
holds the place for it.

Relationship to the research
----------------------------
This application is a consumer of `experiments/final/`, never a producer. It
loads fitted pipelines, reads thresholds, and predicts. It does not fit, tune,
evaluate, or touch any sealed test partition, and it writes nothing back into
the research tree.
"""

from __future__ import annotations

import math
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.backend import config
from app.backend.predictor import PredictionError, predict, warm_up
from app.backend.research import router as research_router
from app.backend.schemas import (
    DatasetInfo,
    HealthResponse,
    MetricsRequest,
    ModelInfoResponse,
    PredictionResponse,
    feature_catalogue,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load every model at startup.

    A missing or unfitted artefact is a deployment problem, and it is better
    discovered when the process starts than when the first user asks for a
    prediction.
    """
    app.state.model_status = warm_up()
    yield


app = FastAPI(
    title=config.API_TITLE,
    version=config.API_VERSION,
    description=("Serves the frozen Phase 11 final models. Prediction only: "
                 "no training, no tuning, no test-set access."),
    lifespan=lifespan,
)

# The React front end will be served from a different origin in development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173",
                   "http://127.0.0.1:3000", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Reporting routes live in their own module so that publishing a result can
# never alter how a prediction is made.
app.include_router(research_router)


def _json_safe(value: Any) -> Any:
    """Make a rejected input value safe to echo back in an error body.

    FastAPI's 422 response repeats the offending input, and `NaN`/`Infinity`
    cannot be encoded as standard JSON — so a request carrying one was being
    rejected correctly by the validator and then failing during error
    serialisation, turning a clean 422 into an unhandled 500. Non-finite
    numbers are therefore rendered as their textual form, which is what the
    client needs to see anyway.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    # Pydantic puts the originating exception object in `ctx`, which is not
    # serialisable either. A total fallback is needed, not just a float case:
    # anything that is not JSON-native becomes its text form.
    return str(value)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request,
                                   exc: RequestValidationError) -> JSONResponse:
    """Return a JSON-safe 422 that names what was wrong with the request."""
    return JSONResponse(status_code=422,
                        content={"detail": _json_safe(exc.errors())})


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness, plus whether every final model actually loaded."""
    try:
        status = getattr(app.state, "model_status", None) or warm_up()
        available = sorted(config.datasets())
    except config.ArtefactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    loadable = bool(status) and all(status.values())
    return HealthResponse(
        status="ok" if loadable else "degraded",
        model_family=config.model_family(),
        datasets_available=available,
        models_loadable=loadable,
        n_features=config.N_FEATURES,
    )


@app.get("/api/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    """What the service serves, read from the frozen artefacts."""
    try:
        manifest = config.manifest()
        thresholds = config.thresholds()
        hyperparameters = config.hyperparameters()
        rows = []
        for dataset in config.datasets():
            threshold = thresholds[dataset]
            fitted = hyperparameters[dataset]
            rows.append(DatasetInfo(
                dataset=dataset,
                threshold=float(threshold["primary_threshold"]),
                threshold_policy=str(threshold["primary_policy"]),
                threshold_source=str(threshold["threshold_source"]),
                hyperparameters=fitted["selected_config"],
                n_train=fitted["n_train"],
                n_defective_train=fitted["n_defective_train"],
                model_artifact=fitted["model_artifact"],
            ))
    except (config.ArtefactError, KeyError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ModelInfoResponse(
        model_family=config.model_family(),
        decision=int(manifest.get("decision", 15)),
        phase=int(manifest.get("phase", 11)),
        feature_config=str(manifest.get("feature_config", "")),
        duplicate_policy=str(manifest.get("duplicate_policy", "")),
        balancing=str(manifest.get("balancing", "")),
        n_features=config.N_FEATURES,
        features=feature_catalogue(),
        datasets=rows,
        seed=int(manifest.get("seed", 42)),
        design_fingerprint=str(manifest.get("decision15_design_sha256", "")),
    )


@app.post("/api/predict-metrics", response_model=PredictionResponse)
def predict_metrics(request: MetricsRequest) -> PredictionResponse:
    """Score one module. Validation has already run in the request model."""
    try:
        result = predict(request.dataset, request.metrics)
    except PredictionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except config.ArtefactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return PredictionResponse(**result)
