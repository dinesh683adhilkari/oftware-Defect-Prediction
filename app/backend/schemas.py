"""Request and response contracts for the prediction service.

Validation is deliberately strict. The fitted pipelines were trained on exactly
21 metrics in one order, and a request that is merely *close* to that — a
missing metric, a misspelled name, a string where a number belongs — would
otherwise reach the model and produce a confident-looking number from the wrong
inputs. Every such request is refused with a message naming the problem.

Why the metrics arrive as a mapping rather than named fields
-------------------------------------------------------------
Several canonical metrics are not valid Python identifiers — `v(g)`, `ev(g)`,
`iv(g)` — so a model with one field per metric would have to rename them, and
the API would stop speaking the vocabulary the research uses. A mapping keeps
the canonical names exact and moves the checking into one validator.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.backend.config import DESCRIPTIONS, FEATURES, N_FEATURES


class MetricsRequest(BaseModel):
    """One module's 21 software metrics, plus the project to score it against."""

    dataset: str = Field(..., description="CM1, JM1, KC1, KC2 or PC1")
    metrics: dict[str, Any] = Field(
        ..., description="All 21 canonical metrics, keyed by their exact names")

    @field_validator("dataset")
    @classmethod
    def _known_dataset(cls, value: str) -> str:
        # Imported lazily: config reads the frozen artefacts, and importing it
        # at module scope would make schema import fail when they are absent.
        from app.backend.config import datasets

        available = datasets()
        if value not in available:
            raise ValueError(
                f"unknown dataset {value!r}; this service serves "
                f"{', '.join(available)}")
        return value

    @field_validator("metrics")
    @classmethod
    def _exactly_the_canonical_metrics(cls, value: dict[str, Any]
                                       ) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("metrics must be an object keyed by metric name")

        supplied = set(value)
        expected = set(FEATURES)
        missing = sorted(expected - supplied, key=FEATURES.index)
        unknown = sorted(supplied - expected)
        if missing:
            raise ValueError(
                f"missing {len(missing)} required metric(s): "
                f"{', '.join(missing)}")
        if unknown:
            raise ValueError(
                f"unknown metric(s): {', '.join(unknown)}. The model accepts "
                f"exactly the {N_FEATURES} canonical metrics.")

        cleaned: dict[str, float] = {}
        for name in FEATURES:
            raw = value[name]
            # bool is an int subclass, and a boolean metric is a category
            # error rather than a 0/1 measurement, so it is refused.
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(
                    f"{name!r} must be a number, got "
                    f"{type(raw).__name__}: {raw!r}")
            number = float(raw)
            if math.isnan(number):
                raise ValueError(f"{name!r} is NaN; every metric must be a "
                                 "finite number")
            if math.isinf(number):
                raise ValueError(f"{name!r} is infinite; every metric must be "
                                 "a finite number")
            cleaned[name] = number
        return cleaned

    def ordered_values(self) -> list[float]:
        """The metrics in canonical order — the order the pipeline expects."""
        return [self.metrics[name] for name in FEATURES]


class PredictionResponse(BaseModel):
    dataset: str
    model: str
    prediction: int = Field(..., description="1 if defective, 0 otherwise")
    label: str
    score: float = Field(..., description="Positive-class score")
    threshold: float
    metrics: dict[str, float]


class FeatureInfo(BaseModel):
    name: str
    position: int = Field(..., description="Index in the canonical order")
    description: str


class DatasetInfo(BaseModel):
    dataset: str
    threshold: float
    threshold_policy: str
    threshold_source: str
    hyperparameters: dict[str, Any]
    n_train: int
    n_defective_train: int
    model_artifact: str


class ModelInfoResponse(BaseModel):
    model_family: str
    decision: int
    phase: int
    feature_config: str
    duplicate_policy: str
    balancing: str
    n_features: int
    features: list[FeatureInfo]
    datasets: list[DatasetInfo]
    seed: int
    design_fingerprint: str


class HealthResponse(BaseModel):
    status: str
    model_family: str
    datasets_available: list[str]
    models_loadable: bool
    n_features: int


def feature_catalogue() -> list[FeatureInfo]:
    """The canonical metrics with their meanings, in order."""
    return [
        FeatureInfo(name=name, position=index,
                    description=DESCRIPTIONS.get(name, ""))
        for index, name in enumerate(FEATURES)
    ]
