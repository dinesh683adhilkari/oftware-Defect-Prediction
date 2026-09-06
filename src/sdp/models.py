"""Model registry and the leakage-safe preprocessing pipeline.

Every estimator in this study is reached through one common interface, so that
comparisons are between algorithms rather than between accidentally different
preprocessing.

The pipeline contract (Decisions 4 and 6 of the methodology freeze)
-------------------------------------------------------------------
Each model is wrapped in an ``imblearn.pipeline.Pipeline`` whose steps are:

1. ``impute`` - ``SimpleImputer(strategy="median")``. Applied universally, even
   though only JM1 contains missing values (5 rows), so that every model sees an
   identical preprocessing contract. It is a no-op where nothing is missing.
2. ``scale`` - ``RobustScaler``, **only for models that need it**. Tree-based
   models are invariant to monotone transformations, so scaling them adds
   nothing and costs interpretability; Decision 6 forbids giving it to them.
3. ``balance`` - a resampler, inserted only when a balancing strategy is
   configured. ``imblearn``'s Pipeline applies it during ``fit`` and **bypasses
   it during ``transform``/``predict``**, which is precisely what keeps
   resampling inside the training fold. This is the reason the study uses
   imblearn's Pipeline rather than scikit-learn's.
4. ``model`` - the estimator.

Because the whole thing is one estimator, ``cross_validate`` fits every step on
the training fold only. No imputer, scaler or resampler ever observes the
validation fold, and none of them ever observes the sealed test set.

Why RobustScaler
----------------
Phase 3 measured skewness of 1.05-46.21 across all 105 dataset x feature
combinations, with mean/median ratios up to 32x. ``StandardScaler`` centres on a
mean that those extremes drag around; ``RobustScaler`` uses the median and IQR.
This is a defensible default, not a tuned choice - alternatives
(``QuantileTransformer``, ``log1p``) become a hyperparameter in Phase 7.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sdp.config import RANDOM_SEED

# ---------------------------------------------------------------------------
# Balancing strategies
# ---------------------------------------------------------------------------
#: Phase 4 runs the unbalanced baseline only. The original phase plan introduces
#: imbalance-aware methods in Phase 6; this constant is the single place the grid
#: is widened when that phase begins.
BALANCING_NONE: str = "none"

# ---------------------------------------------------------------------------
# Score scales
# ---------------------------------------------------------------------------
#: A model scored through ``predict_proba`` emits a probability in [0, 1].
SCALE_PROBABILITY: str = "probability"

#: A model scored through ``decision_function`` emits a signed margin on an
#: arbitrary, model-specific scale that is NOT bounded and may be negative.
SCALE_DECISION_FUNCTION: str = "decision_function"

SCORE_SCALES: tuple[str, ...] = (SCALE_PROBABILITY, SCALE_DECISION_FUNCTION)


@dataclass(frozen=True)
class ModelSpec:
    """One entry in the model registry.

    Attributes
    ----------
    needs_scaling:
        Whether the estimator is sensitive to feature scale. Tree-based models
        are not, and Decision 6 forbids scaling them.
    accepts_seed:
        Whether the constructor takes ``random_state``. Deterministic estimators
        (k-NN, the majority baseline) do not.
    is_baseline:
        Marks the trivial reference model. Its scores are the floor every real
        model must clear, not a competitor.
    """

    name: str
    factory: Callable[..., Any]
    params: dict[str, Any] = field(default_factory=dict)
    needs_scaling: bool = False
    accepts_seed: bool = True
    is_baseline: bool = False
    #: Scale of the continuous score this estimator emits. Thresholds live on
    #: this scale, so values are only comparable between models that share it.
    score_scale: str = SCALE_PROBABILITY
    notes: str = ""


def _xgboost_factory(**kwargs):
    """Import XGBoost lazily so the rest of the package works without it."""
    from xgboost import XGBClassifier

    return XGBClassifier(**kwargs)


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "majority": ModelSpec(
        name="majority",
        factory=DummyClassifier,
        params={"strategy": "most_frequent"},
        accepts_seed=False,
        is_baseline=True,
        notes=(
            "Predicts the majority class for every module. Scores 79.50-93.06% "
            "accuracy on these datasets with zero recall - the reference that "
            "makes accuracy unusable as a selection metric."
        ),
    ),
    "logistic_regression": ModelSpec(
        name="logistic_regression",
        factory=LogisticRegression,
        # A high iteration cap: these features are on wildly different scales
        # even after robust scaling, and the default 100 does not converge.
        params={"max_iter": 5000, "solver": "lbfgs"},
        needs_scaling=True,
        notes="Interpretable linear baseline.",
    ),
    "decision_tree": ModelSpec(
        name="decision_tree",
        factory=DecisionTreeClassifier,
        params={},
        notes="Unpruned by default; high variance is expected and informative.",
    ),
    "random_forest": ModelSpec(
        name="random_forest",
        factory=RandomForestClassifier,
        params={"n_estimators": 300, "n_jobs": -1},
    ),
    "gradient_boosting": ModelSpec(
        name="gradient_boosting",
        factory=GradientBoostingClassifier,
        params={},
        notes="Classic sklearn boosting; slower than the histogram variants.",
    ),
    "hist_gradient_boosting": ModelSpec(
        name="hist_gradient_boosting",
        factory=HistGradientBoostingClassifier,
        params={},
        notes="Modern baseline; handles NaN natively, though the pipeline "
              "imputes first so every model sees the same inputs.",
    ),
    "xgboost": ModelSpec(
        name="xgboost",
        factory=_xgboost_factory,
        params={"n_estimators": 300, "tree_method": "hist", "n_jobs": -1,
                "eval_metric": "logloss"},
    ),
    "svm": ModelSpec(
        name="svm",
        factory=SVC,
        # The `probability` parameter is deliberately not passed at all: it
        # defaults to False, and scikit-learn 1.9 deprecates passing it. Platt
        # calibration would fit an internal 5-fold model, roughly 5x the cost,
        # and buys nothing for ranking metrics - AP and ROC-AUC depend only on
        # the ordering, so decision_function is used instead.
        params={"kernel": "rbf", "cache_size": 512},
        needs_scaling=True,
        score_scale=SCALE_DECISION_FUNCTION,
        notes="O(n^2)-O(n^3) in samples; the runtime driver on JM1. Scored "
              "through decision_function, so its thresholds are signed margins "
              "and are NOT comparable with the probability thresholds of every "
              "other model.",
    ),
    "knn": ModelSpec(
        name="knn",
        factory=KNeighborsClassifier,
        params={"n_neighbors": 5, "n_jobs": -1},
        needs_scaling=True,
        accepts_seed=False,
        notes="Distance-based, so scaling is essential.",
    ),
}

#: Canonical evaluation order: baseline first, then increasing complexity.
MODEL_ORDER: tuple[str, ...] = (
    "majority",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "hist_gradient_boosting",
    "xgboost",
    "svm",
    "knn",
)


class ModelError(KeyError):
    """Raised when an unknown model is requested."""


def build_estimator(model_name: str, *, seed: int = RANDOM_SEED):
    """Instantiate one estimator with its registered parameters and the seed."""
    if model_name not in MODEL_REGISTRY:
        raise ModelError(
            f"Unknown model {model_name!r}. Registered: {sorted(MODEL_REGISTRY)}"
        )
    spec = MODEL_REGISTRY[model_name]
    params = dict(spec.params)
    if spec.accepts_seed:
        params["random_state"] = seed
    return spec.factory(**params)


def build_resampler(balancing: str, *, seed: int = RANDOM_SEED):
    """Return a resampler for the named balancing strategy, or ``None``.

    Phase 4 registers only ``"none"``. Phase 6 extends this function; keeping it
    here means the pipeline structure does not change when it does, so the
    leakage guarantees established now continue to hold.
    """
    if balancing == BALANCING_NONE:
        return None
    raise ValueError(
        f"Unknown balancing strategy {balancing!r}. Phase 4 registers only "
        f"{BALANCING_NONE!r}; imbalance-aware methods are introduced in Phase 6."
    )


def build_pipeline(
    model_name: str,
    *,
    balancing: str = BALANCING_NONE,
    seed: int = RANDOM_SEED,
) -> ImbPipeline:
    """Assemble the full leakage-safe pipeline for one model.

    Every step is fitted by ``fit`` on whatever data it is given, so when the
    pipeline is handed to ``cross_validate`` it is fitted on the training fold
    alone. Nothing here ever sees validation or test data.
    """
    spec = MODEL_REGISTRY[model_name] if model_name in MODEL_REGISTRY else None
    if spec is None:
        raise ModelError(
            f"Unknown model {model_name!r}. Registered: {sorted(MODEL_REGISTRY)}"
        )

    steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]

    if spec.needs_scaling:
        steps.append(("scale", RobustScaler()))

    resampler = build_resampler(balancing, seed=seed)
    if resampler is not None:
        steps.append(("balance", resampler))

    steps.append(("model", build_estimator(model_name, seed=seed)))
    return ImbPipeline(steps)


def score_scale(model_name: str) -> str:
    """Scale of the continuous score a model emits.

    Threshold values live on this scale. Averaging a probability threshold with
    an SVM decision margin produces a number that describes nothing - it was how
    an impossible "negative average threshold" appeared in an early Phase 5
    table - so anything that aggregates thresholds must group by this field.
    """
    if model_name not in MODEL_REGISTRY:
        raise ModelError(
            f"Unknown model {model_name!r}. Registered: {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[model_name].score_scale


def preprocessing_description(model_name: str, balancing: str) -> str:
    """One-line record of the preprocessing a result row was produced under."""
    spec = MODEL_REGISTRY[model_name]
    parts = ["SimpleImputer(median)"]
    if spec.needs_scaling:
        parts.append("RobustScaler")
    else:
        parts.append("no-scaling(tree-based)")
    parts.append(f"balancing={balancing}")
    return " -> ".join(parts)
