"""Phase 10: SHAP explainability (Decision 14).

What this module does
---------------------
For one (dataset, duplicate policy, model) cell:

1. Fit **one deployable model** on the training partition — inner 5-fold CV over
   the frozen Phase 7 search spaces, highest mean inner-fold AP, earliest
   candidate on a tie, then a single refit on the whole training partition.
2. Draw a **class-stratified sample of min(n_train, 500)** training rows at seed
   42. The sample depends on (dataset, policy, seed) and **not on the model**,
   so all six models in a cell are explained on identical observations.
3. Push that sample and a 100-row class-stratified background through the
   fitted pipeline's **preprocessing prefix**, then hand the transformed
   matrices and the fitted **estimator** to the frozen explainer.
4. Validate the result is exactly `(n_explained, 21)`, finite, in canonical
   feature order.

What it deliberately does not do
--------------------------------
It never reads the sealed test partition — neither its features nor its labels
— never invokes the sealed-test evaluation helper, never persists a fitted
model, and emits **no performance metric of any kind**: no average precision,
no ROC-AUC, no ranking of models by quality. Phase 10 describes what a model
uses; it must not become a channel through which model selection happens (see
`policy.MODEL_SELECTION_FIREWALL`).

Those attribute and function names are deliberately absent from this module, so
that `test_no_phase10_module_references_the_sealed_test_partition` is a check
on real code references rather than on prose that merely mentions them.

Why SHAP sees the estimator and not the pipeline
------------------------------------------------
Handing an sklearn pipeline to an explainer forces the model-agnostic path even
for a tree, and the resulting attributions are to *pipeline inputs* rather than
to the estimator's own features. The prefix is therefore applied to the data
first and the bare estimator is explained. Median imputation neither reorders
nor drops columns, so for the four tree models the estimator sees the 21
canonical features in canonical order and in original units. For
`logistic_regression` and `svm` it sees RobustScaler-transformed values — but
RobustScaler is affine per feature, so the attribution to feature *j* is the
same number either way; only the *value* axis of a dependence plot would need
the original units.

The SVM is on a different scale
-------------------------------
The configured `SVC` provides no `predict_proba` (Decision 8 removed it), so
`PermutationExplainer` is driven by `decision_function` and the SVM's
attributions are **signed margins**, while the other five are on their
predictive-output scales. This is why Decision 14 forbids pooling raw SHAP
magnitudes across models, and why only normalised importance, within-cell rank
and direction are compared across cells.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sdp.config import RANDOM_SEED
from sdp.cross_project import SourceModel, fit_source_model
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import EXPLAINABILITY_DIR, OOF_DIR
from sdp.policy import (
    EXPLAIN_BACKGROUND_SIZE,
    EXPLAIN_SAMPLE_MAX,
    FORBIDDEN_PHASE10_METRIC_FIELDS,
    PHASE10_BALANCING,
    PHASE10_MODELS,
    SHAP_POSITIVE_CLASS_INDEX,
    ExplainabilityError,
    explain_sample_size,
    phase10_design_fingerprint,
    validate_explainer,
)
from sdp.splits import make_split

FEATURES = list(CANONICAL_FEATURES)
N_FEATURES = len(FEATURES)


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------
def fit_explainability_model(dataset: str, model: str, duplicate_policy: str,
                             *, seed: int = RANDOM_SEED,
                             split=None) -> SourceModel:
    """The one deployable model for a cell (Decision 14, D1).

    A thin, deliberately named delegation to `cross_project.fit_source_model`,
    which already performs exactly the six frozen steps: training partition
    only, inner 5-fold CV, frozen Phase 7 search spaces, highest mean inner AP,
    earliest-candidate tie-break, one refit on the complete training partition.

    The delegation is named rather than inlined so that Phase 10 reads as an
    explainability fit and not as cross-project transfer. **No target-side
    logic is involved and nothing is persisted to `models/`.**
    """
    if model not in PHASE10_MODELS:
        raise ExplainabilityError(
            f"{model!r} is not a Phase 10 confirmatory model; the frozen set "
            f"is {list(PHASE10_MODELS)}"
        )
    return fit_source_model(dataset, model, duplicate_policy, seed=seed,
                            balancing=PHASE10_BALANCING, split=split)


# ---------------------------------------------------------------------------
# Sampling (Decision 14, D3)
# ---------------------------------------------------------------------------
def stratified_sample(y: pd.Series, size: int, *,
                      seed: int = RANDOM_SEED) -> np.ndarray:
    """Class-stratified row positions, deterministic under ``seed``.

    Returns **sorted positional indices** into the training partition. Sorting
    makes the sample a set rather than an order, so two calls that select the
    same rows are byte-identical regardless of how the classes interleave.

    Proportional allocation with a floor of one row per class: on PC1 the
    positive class is under 7% of the data, and a sample with no positives
    would make the explanation meaningless.
    """
    labels = np.asarray(y).astype(int)
    n = len(labels)
    if size >= n:
        return np.arange(n)

    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    chosen: list[np.ndarray] = []
    allocated = 0
    for index, (label, count) in enumerate(zip(classes, counts, strict=True)):
        positions = np.flatnonzero(labels == label)
        if index == len(classes) - 1:
            take = size - allocated                    # remainder to the last
        else:
            take = max(1, int(round(size * count / n)))
        take = int(min(max(take, 1), len(positions)))
        chosen.append(rng.choice(positions, size=take, replace=False))
        allocated += take
    return np.sort(np.concatenate(chosen))


def explained_rows(dataset: str, duplicate_policy: str, *,
                   seed: int = RANDOM_SEED, split=None) -> np.ndarray:
    """The rows a cell explains — a function of the CELL, not of the model.

    Decision 14 requires all six models in a cell to be explained on identical
    observations, so this takes no model argument. Passing one would be the
    obvious way to break the comparison without noticing.
    """
    if split is None:
        split = make_split(dataset, duplicate_policy, seed=seed)
    return stratified_sample(split.y_train,
                             explain_sample_size(split.n_train), seed=seed)


def background_rows(dataset: str, duplicate_policy: str, *,
                    seed: int = RANDOM_SEED, split=None) -> np.ndarray:
    """The 100-row class-stratified reference sample, training rows only."""
    if split is None:
        split = make_split(dataset, duplicate_policy, seed=seed)
    size = min(EXPLAIN_BACKGROUND_SIZE, split.n_train)
    return stratified_sample(split.y_train, size, seed=seed)


# ---------------------------------------------------------------------------
# Preprocessing prefix
# ---------------------------------------------------------------------------
def transform_for_estimator(source_model: SourceModel,
                            X: pd.DataFrame) -> np.ndarray:
    """Apply the fitted pipeline's preprocessing, stopping before the model.

    The prefix is already fitted — on the training partition, by
    `fit_explainability_model` — so this only transforms. Nothing is refitted
    here, which is what keeps the explanation consistent with the model being
    explained.
    """
    transformed: Any = X
    for name, step in source_model.pipeline.steps[:-1]:
        transformed = step.transform(transformed)
    array = np.asarray(transformed, dtype="float64")
    if array.shape[1] != N_FEATURES:
        raise ExplainabilityError(
            f"preprocessing produced {array.shape[1]} columns, expected "
            f"{N_FEATURES}; the canonical feature set must survive the prefix"
        )
    return array


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
def _positive_class_slice(values: Any, n_explained: int) -> np.ndarray:
    """Reduce a SHAP result to ``(n_explained, 21)``, refusing anything else.

    `random_forest` verifiably returns `(n, 21, 2)` while the other tree models
    return `(n, 21)`. A list of per-class arrays is also possible from some
    explainer/model combinations. Every accepted shape is handled explicitly;
    anything else raises rather than being reshaped into something plausible.
    """
    if isinstance(values, list):
        if len(values) <= SHAP_POSITIVE_CLASS_INDEX:
            raise ExplainabilityError(
                f"SHAP returned a {len(values)}-element list; no positive "
                f"class at index {SHAP_POSITIVE_CLASS_INDEX}"
            )
        array = np.asarray(values[SHAP_POSITIVE_CLASS_INDEX], dtype="float64")
    else:
        array = np.asarray(values, dtype="float64")
        if array.ndim == 3:
            if array.shape[2] <= SHAP_POSITIVE_CLASS_INDEX:
                raise ExplainabilityError(
                    f"3-D SHAP output {array.shape} has no class index "
                    f"{SHAP_POSITIVE_CLASS_INDEX}"
                )
            array = array[..., SHAP_POSITIVE_CLASS_INDEX]
        elif array.ndim != 2:
            raise ExplainabilityError(
                f"SHAP returned a {array.ndim}-D array of shape {array.shape}; "
                "Decision 14 accepts only 2-D or per-class 3-D output"
            )
    validate_shap_matrix(array, n_explained)
    return array


def validate_shap_matrix(values: np.ndarray, n_explained: int) -> None:
    """Every rejection Decision 14 requires, in one place."""
    if values.shape != (n_explained, N_FEATURES):
        raise ExplainabilityError(
            f"SHAP matrix is {values.shape}, expected "
            f"({n_explained}, {N_FEATURES})"
        )
    if not np.isfinite(values).all():
        n_nan = int(np.isnan(values).sum())
        n_inf = int(np.isinf(values).sum())
        raise ExplainabilityError(
            f"SHAP matrix contains {n_nan} NaN and {n_inf} Inf values; "
            "Decision 14 rejects non-finite attributions"
        )


def compute_shap(source_model: SourceModel, X_explained: pd.DataFrame,
                 X_background: pd.DataFrame, *,
                 seed: int = RANDOM_SEED) -> tuple[np.ndarray, str]:
    """SHAP values for one cell, using the frozen explainer for its model.

    Raises `ExplainabilityError` if the configured explainer fails. It is never
    swapped for a working one: a silent substitution would change the
    methodology without changing the freeze document, and — because the SVM's
    model-agnostic attributions are on a different scale from the tree models'
    — would make incomparable numbers look comparable.
    """
    import shap

    model = source_model.model
    explainer_name = validate_explainer(model)
    estimator = source_model.pipeline.named_steps["model"]
    explained = transform_for_estimator(source_model, X_explained)
    background = transform_for_estimator(source_model, X_background)
    n_explained = len(explained)

    try:
        if explainer_name == "TreeExplainer":
            explainer = shap.TreeExplainer(estimator)
            raw = explainer.shap_values(explained, check_additivity=False)
        elif explainer_name == "LinearExplainer":
            explainer = shap.LinearExplainer(estimator, background)
            raw = explainer.shap_values(explained)
        elif explainer_name == "PermutationExplainer":
            # The configured SVC has no predict_proba, so the explanation is
            # of the decision-function margin. Not converted, not calibrated.
            if hasattr(estimator, "predict_proba"):
                score_fn = lambda data: estimator.predict_proba(data)[:, 1]  # noqa: E731
            elif hasattr(estimator, "decision_function"):
                score_fn = estimator.decision_function
            else:
                raise ExplainabilityError(
                    f"{model!r} exposes neither predict_proba nor "
                    "decision_function"
                )
            explainer = shap.PermutationExplainer(score_fn, background,
                                                  seed=seed)
            raw = explainer(explained, max_evals=2 * N_FEATURES + 1).values
        else:
            raise ExplainabilityError(
                f"{explainer_name!r} is not a frozen Phase 10 explainer"
            )
    except ExplainabilityError:
        raise
    except Exception as exc:
        raise ExplainabilityError(
            f"the frozen explainer {explainer_name} failed for {model!r}: "
            f"{type(exc).__name__}: {exc}. Decision 14 forbids substituting a "
            "different explainer; amend the decision or fix the cause."
        ) from exc

    return _positive_class_slice(raw, n_explained), explainer_name


# ---------------------------------------------------------------------------
# One cell, end to end
# ---------------------------------------------------------------------------
@dataclass
class CellExplanation:
    """Everything one explainability cell produces. No performance metric."""

    dataset: str
    duplicate_policy: str
    model: str
    explainer: str
    shap_values: np.ndarray
    row_index: np.ndarray
    background_index: np.ndarray
    X_explained: np.ndarray
    feature_names: list[str] = field(default_factory=lambda: list(FEATURES))
    selected_config: str = ""
    n_explained: int = 0
    n_background: int = 0
    n_train: int = 0
    seed: int = RANDOM_SEED
    fit_seconds: float = 0.0
    shap_seconds: float = 0.0

    def importance(self) -> pd.DataFrame:
        """Per-feature global importance for this cell (Decision 14, §8)."""
        return feature_importance(self.shap_values, dataset=self.dataset,
                                  duplicate_policy=self.duplicate_policy,
                                  model=self.model,
                                  n_explained=self.n_explained,
                                  n_background=self.n_background)


def explain_cell(dataset: str, model: str, duplicate_policy: str, *,
                 seed: int = RANDOM_SEED, split=None,
                 source_model: SourceModel | None = None) -> CellExplanation:
    """Fit one deployable model and explain it. Training data only."""
    if split is None:
        split = make_split(dataset, duplicate_policy, seed=seed)

    started = time.perf_counter()
    if source_model is None:
        source_model = fit_explainability_model(dataset, model,
                                                duplicate_policy, seed=seed,
                                                split=split)
    fit_seconds = time.perf_counter() - started

    rows = explained_rows(dataset, duplicate_policy, seed=seed, split=split)
    background = background_rows(dataset, duplicate_policy, seed=seed,
                                 split=split)
    assert_training_rows(rows, split.n_train, f"{dataset}/{duplicate_policy}")
    assert_training_rows(background, split.n_train,
                         f"{dataset}/{duplicate_policy} background")

    X_explained = split.X_train.iloc[rows]
    X_background = split.X_train.iloc[background]

    started = time.perf_counter()
    values, explainer_name = compute_shap(source_model, X_explained,
                                          X_background, seed=seed)
    shap_seconds = time.perf_counter() - started

    from sdp.tuning import config_signature

    return CellExplanation(
        dataset=dataset, duplicate_policy=duplicate_policy, model=model,
        explainer=explainer_name, shap_values=values, row_index=rows,
        background_index=background,
        X_explained=transform_for_estimator(source_model, X_explained),
        selected_config=config_signature(source_model.selected_config),
        n_explained=len(rows), n_background=len(background),
        n_train=split.n_train, seed=seed,
        fit_seconds=fit_seconds, shap_seconds=shap_seconds,
    )


def assert_training_rows(row_index: np.ndarray, n_train: int,
                         label: str = "") -> None:
    """Every explained row must address the training partition (D14, §19.4).

    The sealed test partition is materialised by `DatasetSplit` whether Phase
    10 wants it or not, so the guarantee has to be asserted on the indices
    rather than inferred from the absence of a call.
    """
    tag = f"{label}: " if label else ""
    row_index = np.asarray(row_index)
    if row_index.size == 0:
        raise ExplainabilityError(f"{tag}empty row index")
    if row_index.min() < 0 or row_index.max() >= n_train:
        raise ExplainabilityError(
            f"{tag}row_index outside range({n_train}); Phase 10 explains "
            "training observations only"
        )
    if len(np.unique(row_index)) != len(row_index):
        raise ExplainabilityError(f"{tag}duplicate row_index values")


# ---------------------------------------------------------------------------
# Global importance (Decision 14, §8)
# ---------------------------------------------------------------------------
def feature_importance(values: np.ndarray, *, dataset: str,
                       duplicate_policy: str, model: str,
                       n_explained: int = 0,
                       n_background: int = 0) -> pd.DataFrame:
    """Mean |SHAP|, normalised importance, signed mean and within-cell rank.

    Ranks are dense and ascending in importance order, ties broken by canonical
    feature order so the table is reproducible. Normalised importance sums to 1
    within a cell; if every attribution is zero the normalisation is undefined
    and reported as NaN rather than silently divided.
    """
    values = np.asarray(values, dtype="float64")
    if values.shape[1] != N_FEATURES:
        raise ExplainabilityError(
            f"expected {N_FEATURES} features, got {values.shape[1]}")

    mean_abs = np.abs(values).mean(axis=0)
    total = mean_abs.sum()
    normalised = mean_abs / total if total > 0 else np.full(N_FEATURES, np.nan)
    signed = values.mean(axis=0)

    frame = pd.DataFrame({
        "dataset": dataset, "duplicate_policy": duplicate_policy,
        "model": model, "feature": FEATURES,
        "mean_absolute_shap": mean_abs,
        "normalized_importance": normalised,
        "signed_mean_shap": signed,
        "n_explained": n_explained, "n_background": n_background,
    })
    # Stable ordering: importance descending, then canonical order on ties.
    frame["_canonical"] = range(N_FEATURES)
    frame = frame.sort_values(["mean_absolute_shap", "_canonical"],
                              ascending=[False, True])
    frame["rank"] = range(1, N_FEATURES + 1)
    return frame.drop(columns="_canonical").reset_index(drop=True)


def assert_no_performance_fields(columns) -> None:
    """Phase 10 must not emit a performance metric (Decision 14, §20).

    Enforced on the output schema itself, because the cheapest way for Phase 10
    to become a hidden model-selection channel is for an AP column to drift
    into a table that is then sorted by it.
    """
    lowered = {str(c).lower() for c in columns}
    offending = sorted(
        c for c in lowered
        for fragment in FORBIDDEN_PHASE10_METRIC_FIELDS
        if fragment in c
    )
    if offending:
        raise ExplainabilityError(
            f"Phase 10 output must carry no performance metric; found "
            f"{offending}"
        )


# ---------------------------------------------------------------------------
# Raw artefacts (Decision 14, D4)
# ---------------------------------------------------------------------------
def artefact_path(dataset: str, duplicate_policy: str, model: str):
    """One .npz per cell, named so a listing is unambiguous."""
    return EXPLAINABILITY_DIR / f"{dataset}__{duplicate_policy}__{model}.npz"


def write_artefact(explanation: CellExplanation, *, directory=None):
    """Persist one cell's raw SHAP output. Never a fitted model."""
    target_dir = directory if directory is not None else EXPLAINABILITY_DIR
    path = (target_dir /
            f"{explanation.dataset}__{explanation.duplicate_policy}"
            f"__{explanation.model}.npz")
    resolved = path.resolve()
    if OOF_DIR.resolve() in resolved.parents:
        raise ExplainabilityError(
            "refusing to write a Phase 10 artefact into an out-of-fold directory"
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        shap_values=explanation.shap_values,
        row_index=explanation.row_index,
        feature_names=np.array(explanation.feature_names, dtype=object),
        X_explained=explanation.X_explained,
        background_index=explanation.background_index,
        dataset=explanation.dataset,
        duplicate_policy=explanation.duplicate_policy,
        model=explanation.model,
        explainer=explanation.explainer,
        seed=explanation.seed,
        design_sha256=phase10_design_fingerprint(),
        shap_version=__import__("shap").__version__,
        test_evaluated=False,
    )
    return path


def read_artefact(dataset: str, duplicate_policy: str, model: str,
                  *, directory=None) -> dict:
    """Load one raw artefact back as a plain dict."""
    target_dir = directory if directory is not None else EXPLAINABILITY_DIR
    path = target_dir / f"{dataset}__{duplicate_policy}__{model}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/10_run_explainability.py")
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


__all__ = [
    "CellExplanation", "EXPLAIN_BACKGROUND_SIZE", "EXPLAIN_SAMPLE_MAX",
    "artefact_path", "assert_no_performance_fields", "assert_training_rows",
    "background_rows", "compute_shap", "explain_cell", "explained_rows",
    "feature_importance", "fit_explainability_model", "read_artefact",
    "stratified_sample", "transform_for_estimator", "validate_shap_matrix",
    "write_artefact",
]
