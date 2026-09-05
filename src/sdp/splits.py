"""Split protocol, and quantification of what crosses the train/test boundary.

The protocol, per duplicate policy, independently:

1. load the dataset (checksum-verified);
2. apply the duplicate policy - this defines the *population*, so it happens
   **before** the split and identically to both partitions;
3. stratified 80/20 train/test split at the frozen seed;
4. **seal the test set** - it is not touched again until a model has been
   selected on cross-validation evidence alone;
5. 5-fold ``StratifiedKFold`` on the training portion only.

Why the contamination report exists
-----------------------------------
Decision 2 retains feature-identical rows carrying conflicting labels, and
Decision 1's primary track retains exact duplicates. Both were deliberate. The
consequence is that a test row can have a feature-identical twin in the training
set, and the study is obliged to say how often - and with which label.

Two distinct phenomena, quantified separately because they bias in opposite
directions:

* **Memorisable overlap** - twin in training carries the *same* label. The model
  can memorise the answer; test scores are optimistically biased.
* **Contradictory overlap** - twin in training carries the *opposite* label. The
  model is trained to give the wrong answer for that test row; no classifier can
  score it correctly. This is a pessimistic bias and a hard ceiling.

Nothing here changes a split. It measures one, so the measurement can be reported
beside every result. The report is computed after the split is fixed and never
feeds back into it - it is a description of the split, not a criterion for
choosing one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from sdp.config import CV_N_SPLITS, RANDOM_SEED, TARGET_COLUMN, TEST_SIZE
from sdp.datasets import CANONICAL_FEATURES, load_dataset
from sdp.policy import apply_duplicate_policy, assert_policy_invariants, validate_policy

FEATURES: list[str] = list(CANONICAL_FEATURES)


@dataclass(frozen=True)
class ContaminationReport:
    """How much of the test set has a feature-identical twin in training."""

    n_test: int
    n_test_with_train_twin: int
    n_test_twin_same_label: int
    n_test_twin_conflicting_label: int
    pct_test_with_train_twin: float
    pct_test_twin_same_label: float
    pct_test_twin_conflicting_label: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetSplit:
    """One sealed split of one dataset under one duplicate policy."""

    dataset: str
    duplicate_policy: str
    seed: int
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    contamination: ContaminationReport

    @property
    def n_train(self) -> int:
        return len(self.X_train)

    @property
    def n_test(self) -> int:
        return len(self.X_test)

    def summary_fields(self) -> dict[str, object]:
        """Provenance fields for the experiment record.

        Deliberately excludes dataset, duplicate_policy and seed: those are
        required positional arguments of ExperimentRecord, and returning them
        here too would let a split and a record disagree about which
        configuration they describe.
        """
        return {
            "test_size": TEST_SIZE,
            "n_rows_total": self.n_train + self.n_test,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_defective_total": int(self.y_train.sum() + self.y_test.sum()),
            "n_defective_train": int(self.y_train.sum()),
            "n_defective_test": int(self.y_test.sum()),
            "defect_rate_train": float(self.y_train.mean()),
            "defect_rate_test": float(self.y_test.mean()),
            **self.contamination.as_dict(),
        }

    def summary(self) -> dict[str, object]:
        """Full human-readable view, including the identity fields."""
        return {
            "dataset": self.dataset,
            "duplicate_policy": self.duplicate_policy,
            "random_seed": self.seed,
            **self.summary_fields(),
        }


def _row_keys(frame: pd.DataFrame) -> np.ndarray:
    """Hashable key per row over the feature columns only.

    Rounded to 6 decimals before hashing so that float representation noise
    cannot make two genuinely identical metric vectors look different. The raw
    metrics are counts and low-precision derived quantities, so this cannot merge
    rows that differ meaningfully.
    """
    # NaN must be replaced before the string join: under pandas 3.0 a missing
    # value survives .astype(str) as a float, and "|".join then raises. -inf is
    # used as the sentinel because no real metric can take that value, so two
    # rows are matched on missingness as well as on their observed values -
    # which is correct, since JM1's five incomplete rows are retained by
    # Decision 4 and must be comparable to one another.
    rounded = frame[FEATURES].round(6).fillna(float("-inf"))
    return pd.util.hash_pandas_object(
        rounded.astype(str).agg("|".join, axis=1), index=False
    ).to_numpy()


def contamination_report(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> ContaminationReport:
    """Measure feature-identical overlap between the training and test sets."""
    train_keys = _row_keys(X_train)
    test_keys = _row_keys(X_test)

    # For each training feature-vector, which labels appear alongside it.
    labels_by_key: dict[int, set[int]] = {}
    for key, label in zip(train_keys, y_train.to_numpy(), strict=True):
        labels_by_key.setdefault(int(key), set()).add(int(label))

    n_twin = n_same = n_conflict = 0
    for key, label in zip(test_keys, y_test.to_numpy(), strict=True):
        train_labels = labels_by_key.get(int(key))
        if train_labels is None:
            continue
        n_twin += 1
        # A test row counts as memorisable if its own label appears among the
        # training labels for that feature vector, and as contradictory if the
        # opposite label does. A vector carrying both labels in training counts
        # in both - which is correct: the model has seen contradictory evidence.
        if int(label) in train_labels:
            n_same += 1
        if (1 - int(label)) in train_labels:
            n_conflict += 1

    n_test = len(X_test)
    pct = (lambda v: 100.0 * v / n_test if n_test else float("nan"))
    return ContaminationReport(
        n_test=n_test,
        n_test_with_train_twin=n_twin,
        n_test_twin_same_label=n_same,
        n_test_twin_conflicting_label=n_conflict,
        pct_test_with_train_twin=pct(n_twin),
        pct_test_twin_same_label=pct(n_same),
        pct_test_twin_conflicting_label=pct(n_conflict),
    )


def make_split(
    dataset: str,
    duplicate_policy: str,
    *,
    seed: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
) -> DatasetSplit:
    """Load a dataset, apply a duplicate policy, and split it.

    The policy is applied **before** splitting because it defines which
    population is under study (Decision 1); applying it afterwards, or to only
    one partition, would make the train and test sets describe different things.
    """
    validate_policy(duplicate_policy)

    source = load_dataset(dataset)                      # checksum-verified
    frame = apply_duplicate_policy(source, duplicate_policy)
    assert_policy_invariants(source, frame, duplicate_policy)

    X = frame[FEATURES]
    y = frame[TARGET_COLUMN]

    # Stratified: the defect class is a 6.94-20.50% minority, and an
    # unstratified draw can leave a test fold whose positive rate differs
    # materially from the population's.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y, shuffle=True,
    )

    return DatasetSplit(
        dataset=dataset,
        duplicate_policy=duplicate_policy,
        seed=seed,
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        contamination=contamination_report(X_train, y_train, X_test, y_test),
    )


def make_cv(*, seed: int = RANDOM_SEED, n_splits: int = CV_N_SPLITS) -> StratifiedKFold:
    """The cross-validation scheme, applied to the TRAINING portion only.

    ``shuffle=True`` with a fixed seed: the source files are not in random order
    (the NASA MDP exports appear to be grouped), so an unshuffled fold assignment
    could align with structure in the file rather than being arbitrary.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cv_scheme_description(n_splits: int = CV_N_SPLITS, seed: int = RANDOM_SEED) -> str:
    """Text recorded in every result row, so the protocol is on the row itself."""
    return f"StratifiedKFold(n_splits={n_splits}, shuffle=True, random_state={seed})"
