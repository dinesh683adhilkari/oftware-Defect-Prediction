"""Phase 8: mutual-information feature selection (Decision 12).

The selector
------------
One pre-declared, model-independent filter:
``SelectKBest(mutual_info_classif)`` with ``discrete_features=False``,
``n_neighbors=3`` and ``random_state=42``.

A filter rather than a wrapper or an embedded importance, because the question
is asked of six models at once. A wrapper would choose features using the very
estimator whose performance is then reported; an embedded importance would make
the selection model-dependent, so `mi_top_10` would mean a different ten
features for a forest than for an SVM and the arms would no longer be
comparable.

Where it sits in the pipeline
-----------------------------
``impute -> select -> scale (where the model needs it) -> estimator``

*After imputation* because mutual information cannot accept NaN, and JM1 has
five rows with missing counts that Decision 4 keeps.

*Before scaling* so that tree models and scaled models receive identical
feature sets in every fold. sklearn's continuous estimator already scales each
feature internally before its k-nearest-neighbour step, so this placement moves
the scores only by the estimator's own noise term - measured at
max |diff| = 1.35e-04 on JM1, with identical top-15 and top-10 sets. Placing it
before scaling makes that agreement structural rather than a coincidence that
happened to hold on the fold someone checked.

Reproducibility
---------------
The continuous estimator adds a small random perturbation to break ties between
identical values, so ``random_state`` is not optional: without it the selected
set varies between runs. It is frozen at 42, and a test asserts that two calls
on the same fold return the same features.

What this module does not claim
-------------------------------
Mutual information is **univariate**: it ranks each feature against the label
independently and is blind to redundancy between features. Seven of these 21
metrics (v, l, d, i, e, b, t) are deterministic functions of the base counts,
so a top-10 set can be - and on JM1 is - largely a set of restatements of the
same underlying quantity. Selection frequency is therefore a record of what the
filter did, **not** a measure of feature importance and not a causal claim.
Explainability is Phase 10's question, not this module's.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from sdp.config import RANDOM_SEED
from sdp.datasets import CANONICAL_FEATURES
from sdp.policy import (
    FEATURE_CONFIG_ALL_21,
    FEATURE_CONFIGS,
    FEATURE_SELECTOR,
    FEATURE_SELECTOR_PARAMS,
    FEATURE_SELECTOR_POSITION,
    PHASE8_BALANCING,
    PHASE8_MODELS,
    feature_config_k,
    validate_feature_config,
)

#: Name of the pipeline step this module inserts.
SELECTOR_STEP: str = "select"

#: Where it goes: straight after `impute`, which is always step 0.
SELECTOR_INDEX: int = 1


def mi_scores(X, y) -> np.ndarray:
    """Mutual information between each feature and the label.

    A named module-level function rather than a ``functools.partial`` so that
    it pickles cleanly into joblib worker processes and shows its own name in a
    pipeline repr. The parameters are the frozen ones in
    ``sdp.policy.FEATURE_SELECTOR_PARAMS``; they are read from there rather
    than repeated, so the policy record and the executed call cannot diverge.
    """
    return mutual_info_classif(
        X, y,
        discrete_features=FEATURE_SELECTOR_PARAMS["discrete_features"],
        n_neighbors=FEATURE_SELECTOR_PARAMS["n_neighbors"],
        random_state=FEATURE_SELECTOR_PARAMS["random_state"],
    )


def build_selector(k: int) -> SelectKBest:
    """A frozen selector keeping the ``k`` highest-scoring features.

    Ties are broken by SelectKBest's own stable argsort, which favours the
    later canonical column. That is deterministic, which is what matters here;
    exact ties between mutual-information scores do not occur in practice
    because the estimator's noise term separates them.
    """
    return SelectKBest(score_func=mi_scores, k=k)


def insert_selector(pipeline: ImbPipeline, feature_config: str) -> ImbPipeline:
    """Return a copy of ``pipeline`` with the selector spliced in.

    ``all_21_features`` inserts **nothing** and returns the pipeline unchanged.
    A pass-through ``SelectKBest(k=21)`` would be equivalent in output but not
    in code path: the baseline arm is meant to be the Phase 7 pipeline exactly,
    so that a contrast between arms measures feature reduction and not an
    incidental difference in how the baseline was assembled.
    """
    validate_feature_config(feature_config)
    k = feature_config_k(feature_config)
    if k is None:
        return pipeline

    steps = list(pipeline.steps)
    if steps[0][0] != "impute":
        raise ValueError(
            f"expected 'impute' as the first pipeline step, found {steps[0][0]!r}; "
            "the selector must sit after imputation because mutual information "
            "cannot accept NaN"
        )
    if any(name == SELECTOR_STEP for name, _ in steps):
        raise ValueError("pipeline already contains a selector step")
    steps.insert(SELECTOR_INDEX, (SELECTOR_STEP, build_selector(k)))
    return ImbPipeline(steps)


def selected_features(pipeline: ImbPipeline) -> list[str]:
    """The canonical feature names a fitted pipeline kept, in canonical order.

    The selector sits immediately after imputation, which neither drops nor
    reorders columns, so its support mask indexes ``CANONICAL_FEATURES``
    directly. For the baseline arm there is no selector and all 21 are
    returned.
    """
    names = list(CANONICAL_FEATURES)
    selector = pipeline.named_steps.get(SELECTOR_STEP)
    if selector is None:
        return names
    mask = selector.get_support()
    if len(mask) != len(names):
        raise ValueError(
            f"selector support has {len(mask)} entries but there are "
            f"{len(names)} canonical features; the selector is not positioned "
            "immediately after imputation"
        )
    return [name for name, keep in zip(names, mask, strict=True) if keep]


def selection_frequency(per_fold: list[list[str]]) -> pd.DataFrame:
    """How often each canonical feature was selected across the outer folds.

    Every canonical feature gets a row, including those never selected, so the
    table is a complete record rather than a list of winners. The denominator
    is the number of outer folds supplied - selection frequency is computed
    from outer folds only and never from the test set or a global fit.
    """
    n_folds = len(per_fold)
    if n_folds == 0:
        raise ValueError("no folds supplied")
    counts = {name: 0 for name in CANONICAL_FEATURES}
    for fold in per_fold:
        for name in fold:
            if name not in counts:
                raise ValueError(f"{name!r} is not a canonical feature")
            counts[name] += 1
    return pd.DataFrame({
        "feature": list(CANONICAL_FEATURES),
        "n_folds_selected": [counts[n] for n in CANONICAL_FEATURES],
        "n_folds": n_folds,
        "selection_frequency": [counts[n] / n_folds for n in CANONICAL_FEATURES],
    })


def design_fingerprint() -> str:
    """SHA-256 of everything Decision 12 freezes about Phase 8's design.

    Stored in the run manifest. A grid resumed after someone changed a K value,
    a selector parameter, the model set or the selector's position would
    otherwise mix two methodologies in one results table without saying so.
    """
    payload = {
        "decision": 12,
        "selector": FEATURE_SELECTOR,
        "selector_params": {k: v for k, v in sorted(FEATURE_SELECTOR_PARAMS.items())},
        "selector_position": FEATURE_SELECTOR_POSITION,
        "feature_configs": list(FEATURE_CONFIGS),
        "k": {c: feature_config_k(c) for c in FEATURE_CONFIGS},
        "models": list(PHASE8_MODELS),
        "balancing": PHASE8_BALANCING,
        "features": list(CANONICAL_FEATURES),
        "seed": RANDOM_SEED,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def n_features_for(feature_config: str) -> int:
    """How many features a configuration ends up using."""
    k = feature_config_k(feature_config)
    return len(CANONICAL_FEATURES) if k is None else k


__all__ = [
    "FEATURE_CONFIG_ALL_21",
    "SELECTOR_STEP",
    "build_selector",
    "design_fingerprint",
    "insert_selector",
    "mi_scores",
    "n_features_for",
    "selected_features",
    "selection_frequency",
]
