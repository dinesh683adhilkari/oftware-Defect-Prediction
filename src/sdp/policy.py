"""Frozen methodology decisions for this study.

This module is the machine-readable form of
``reports/eda/phase3_methodology_freeze.md``. The seven decisions recorded here
were taken by the researcher on the evidence in ``reports/eda/phase3_eda_report.md``
and approved on 2026-09-05, against repository state ``5a66cc7``.

Why the decisions live in code
------------------------------
A methodology recorded only in prose can drift: a later phase quietly changes a
default, and the written protocol and the executed protocol diverge without
anyone noticing. Encoding the decisions here, and asserting them in
``tests/test_policy.py``, means that changing a policy **breaks the build**. A
change then has to be deliberate, visible in a diff, and accompanied by an update
to the freeze document.

Nothing in this module reads or writes ``data/raw``. The raw datasets are frozen
and are never modified.

Scope
-----
These policies define **which population is under study**. They are applied
*before* the train/test split and identically to both partitions. They are not
fold-level transformations and must never be fitted inside cross-validation.
Transformations that *learn parameters* - imputation, scaling, resampling,
feature selection - belong inside the modelling pipeline and are fitted on
training folds only (Decisions 4 and 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sdp.config import INTERIM_DATA_DIR
from sdp.datasets import CANONICAL_FEATURES

# ---------------------------------------------------------------------------
# Freeze metadata
# ---------------------------------------------------------------------------
#: Date the researcher approved the seven decisions below.
METHODOLOGY_FROZEN_ON: str = "2026-09-05"

#: Repository state the decisions were taken against. The commit that *records*
#: the freeze is necessarily a later one; this is the state of the evidence.
METHODOLOGY_FROZEN_AGAINST_COMMIT: str = "5a66cc704db863d4bc79bc591eaaaca1cf31eb57"

#: Human-readable record these constants mirror.
FREEZE_DOCUMENT: str = "reports/eda/phase3_methodology_freeze.md"


@dataclass(frozen=True)
class Decision:
    """One frozen methodological decision."""

    number: int
    title: str
    decision: str
    rationale: str
    forbidden: tuple[str, ...]
    evidence: str


DECISIONS: tuple[Decision, ...] = (
    Decision(
        number=1,
        title="Duplicate policy",
        decision=(
            "Dual-track. The PRIMARY analysis uses the original datasets with no "
            "rows removed. A SENSITIVITY analysis uses a derived copy of each "
            "dataset with exact duplicate rows removed. Both tracks are declared "
            "in advance and both are reported."
        ),
        rationale=(
            "Duplicated rows have roughly half to a third the median loc of their "
            "dataset (KC1 4 vs 9; JM1 7 vs 23), so duplication is concentrated in "
            "small modules and is consistent with the 21-metric suite being unable "
            "to distinguish them, rather than with transcription error. Deleting "
            "them would therefore assert something the evidence does not support. "
            "Keeping them silently would leave KC1 results inflated by an unknown "
            "amount (42.53% exact duplicates). Running both tracks converts the "
            "threat into a measured quantity: the gap between the tracks is the "
            "estimate of duplication bias."
        ),
        forbidden=(
            "removing near-duplicates in either track",
            "removing conflicting-label groups (see Decision 2)",
            "choosing a track after seeing which produces better results",
            "applying de-duplication inside a cross-validation fold",
            "modifying data/raw",
        ),
        evidence="phase3_eda_report.md sections 3 and 5; duplicate_analysis.csv",
    ),
    Decision(
        number=2,
        title="Conflicting labels",
        decision=(
            "Retain all feature-identical observations that carry conflicting "
            "labels, in both tracks. Report them as a threat to validity and "
            "quantify their effect."
        ),
        rationale=(
            "121 conflict groups span the five datasets, covering 22.61% of KC2's "
            "rows and 12.00% of KC1's. Removing them would select observations on "
            "whether they are easy or hard for a classifier, which flatters every "
            "model without improving any. A majority-vote rule is not available "
            "either: 44 of the 121 groups (36%) are tied, so the outcome would be "
            "decided by an arbitrary tie-break. The resulting accuracy ceiling is "
            "a property of the data and is to be reported, not engineered away."
        ),
        forbidden=(
            "deleting conflict groups",
            "majority-vote label resolution",
            "random label selection",
            "manual relabelling",
        ),
        evidence="phase3_eda_report.md section 4; conflict_analysis.csv",
    ),
    Decision(
        number=3,
        title="Status of the D'' (D2) datasets",
        decision=(
            "The five original datasets (CM1, JM1, KC1, KC2, PC1) are the main "
            "study population. CM1_D2, JM1_D2, KC1_D2 and PC1_D2 are "
            "sensitivity/reference datasets only."
        ),
        rationale=(
            "KC2 has no D'' counterpart, so a D''-primary study would cover four "
            "datasets rather than the five required. The cleaning also shifts the "
            "population toward larger modules - KC1's median loc rises 9 -> 20 and "
            "its median Halstead effort 213.97 -> 1600.17 (+648%) - so its higher "
            "defect rate (15.46% -> 25.30%) follows from studying bigger modules, "
            "not from discovering more defects."
        ),
        forbidden=(
            "using a D'' variant as a primary dataset",
            "describing D'' as 'better data' rather than as a different population",
            "comparing a D'' result with a primary result without stating the "
            "population difference",
        ),
        evidence="phase3_eda_report.md section 10; raw_vs_d2_comparison.csv",
    ),
    Decision(
        number=4,
        title="JM1 missing values",
        decision=(
            "Retain the five affected JM1 observations. Missing values are handled "
            "inside the modelling pipeline, with any imputer fitted on the training "
            "portion or fold only. The strategy is documented in the model metadata."
        ),
        rationale=(
            "Five rows (0.046%) each lack the same five columns - uniq_Op, "
            "uniq_Opnd, total_Op, total_Opnd, branchCount - so the missingness is "
            "systematic rather than scattered. Three of the five are defective, but "
            "at n = 5 that ratio carries no statistical weight. Dropping them would "
            "discard three minority-class examples; imputing them in place would "
            "put fitted values into stored data."
        ),
        forbidden=(
            "imputing values into data/raw",
            "imputing on the full dataset before splitting",
            "dropping the rows silently",
        ),
        evidence="phase3_eda_report.md section 6; missing_value_analysis.csv",
    ),
    Decision(
        number=5,
        title="PC1 rows recording loc = 0",
        decision=(
            "Retain all 48 observations. Document them as source-data stub-like "
            "records. Revisit through sensitivity analysis later if they prove "
            "influential."
        ),
        rationale=(
            "All line counts are zero while v(g) and branchCount sit at 1, the "
            "minimum attainable for a connected control-flow graph rather than a "
            "measurement. Only 6 distinct patterns underlie the 48 rows and none is "
            "labelled defective. They read as empty or stub module records, not as "
            "corrupted measurements, and removing them would drop 4.33% of PC1 - "
            "including 48 confirmed non-defective examples from an already severely "
            "imbalanced dataset - on a definitional argument."
        ),
        forbidden=(
            "deleting the rows at this stage",
            "treating them as corrupt without evidence",
        ),
        evidence="phase3_eda_report.md section 9.2; integrity_analysis.csv",
    ),
    Decision(
        number=6,
        title="Skewness, outliers and scaling",
        decision=(
            "No observation is removed for being statistically extreme, and no "
            "dataset-wide transformation is applied. Scaling and transformation, "
            "where a model requires them, are steps inside a model-specific "
            "pipeline, fitted on training data only. Tree-based models receive no "
            "scaling."
        ),
        rationale=(
            "All 105 dataset x feature combinations are right-skewed (1.05-46.21); "
            "a 9-10% outlier rate at the median feature is the 1.5 x IQR fence "
            "behaving as designed on skewed count data, not evidence of corrupt "
            "data. A large, genuinely complex module is a valid extreme "
            "observation. Tree ensembles are invariant to monotone transformations, "
            "so scaling them adds nothing and costs interpretability."
        ),
        forbidden=(
            "removing rows because they exceed a Tukey fence",
            "transforming the stored datasets",
            "fitting a scaler on the full dataset or on the test set",
        ),
        evidence="phase3_eda_report.md section 7; skewness_outliers.csv",
    ),
    Decision(
        number=7,
        title="KC1 / KC2 reporting caveat",
        decision=(
            "Every per-dataset result for KC1 and KC2 is reported alongside its "
            "duplicate rate and conflict-row share, and the influence of that "
            "structure is quantified through the sensitivity track rather than "
            "merely noted."
        ),
        rationale=(
            "KC1 carries 42.53% exact duplicates and 12.00% conflicting rows; KC2 "
            "carries 28.16% and 22.61%. A strong result on either dataset is "
            "uninterpretable without that context, and the imbalance in duplicate "
            "rates across datasets contaminates the cross-dataset comparison in "
            "RQ2, not only the individual scores."
        ),
        forbidden=(
            "reporting a KC1 or KC2 result without its duplicate context",
            "presenting the duplication as a generic limitation without numbers",
        ),
        evidence="phase3_eda_report.md sections 3, 4 and 11",
    ),
)

DECISIONS_BY_NUMBER: dict[int, Decision] = {d.number: d for d in DECISIONS}


# ---------------------------------------------------------------------------
# Decision 1, operationalised
# ---------------------------------------------------------------------------
#: The primary track: the original population, nothing removed.
DUPLICATE_POLICY_PRIMARY: str = "primary_all_rows"

#: The sensitivity track: exact duplicate rows removed, nothing else.
DUPLICATE_POLICY_SENSITIVITY: str = "sensitivity_exact_dedup"

#: The complete, closed set of duplicate policies. Adding a third policy is a
#: methodological change and must go through the freeze document.
DUPLICATE_POLICIES: tuple[str, ...] = (
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
)

POLICY_DESCRIPTIONS: dict[str, str] = {
    DUPLICATE_POLICY_PRIMARY: (
        "Original dataset, no rows removed. Preserves the source population and "
        "comparability with published defect-prediction studies."
    ),
    DUPLICATE_POLICY_SENSITIVITY: (
        "Exact duplicate rows removed (identical in all 21 features AND the "
        "label). Conflicting-label groups survive as one row per label. "
        "Near-duplicates are NOT removed."
    ),
}

#: Where the derived sensitivity datasets are written. Under data/interim
#: because they are derived, regenerable artefacts - never under data/raw.
DERIVED_DIR: Path = INTERIM_DATA_DIR / "sensitivity_dedup"

_FEATURES: list[str] = list(CANONICAL_FEATURES)


class PolicyError(ValueError):
    """Raised when an unknown or unfrozen policy is requested."""


def validate_policy(policy: str) -> str:
    """Reject any policy that is not one of the two frozen tracks."""
    if policy not in DUPLICATE_POLICIES:
        raise PolicyError(
            f"Unknown duplicate policy {policy!r}. The frozen set is "
            f"{DUPLICATE_POLICIES}. Adding a policy requires updating "
            f"{FREEZE_DOCUMENT} and sdp.policy, not an ad-hoc argument."
        )
    return policy


def apply_duplicate_policy(df: pd.DataFrame, policy: str) -> pd.DataFrame:
    """Return the dataset for one track. The input frame is never modified.

    ``primary_all_rows`` returns an unchanged copy.

    ``sensitivity_exact_dedup`` removes rows identical to an earlier row in
    **both** the 21 features and the label. ``keep="first"`` is used; which
    member of a set of identical rows survives is immaterial precisely because
    they are identical. Conflicting-label groups are preserved (they reduce to
    one row per label, so the group remains a conflict), and near-duplicates are
    untouched - both required by Decisions 1 and 2.
    """
    validate_policy(policy)
    if policy == DUPLICATE_POLICY_PRIMARY:
        return df.copy()
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def removed_row_indices(df: pd.DataFrame, policy: str) -> list[int]:
    """Original row indices the policy would drop. Empty for the primary track."""
    validate_policy(policy)
    if policy == DUPLICATE_POLICY_PRIMARY:
        return []
    return [int(i) for i in df.index[df.duplicated(keep="first")]]


def conflict_group_count(df: pd.DataFrame) -> int:
    """Number of feature-identical groups carrying more than one label."""
    from sdp.config import TARGET_COLUMN

    return int(
        (df.groupby(_FEATURES, dropna=False)[TARGET_COLUMN].nunique() > 1).sum()
    )


def assert_policy_invariants(before: pd.DataFrame, after: pd.DataFrame,
                             policy: str) -> None:
    """Check that a track's output honours the frozen decisions.

    Enforced here rather than only in tests, so that a violation is caught at the
    moment data is produced:

    * **Decision 2** - the number of conflicting-label groups is unchanged.
      De-duplication reduces a conflict group to one row per label, so the group
      still carries two labels and still counts.
    * **Decision 1** - the sensitivity track removes exactly the exact
      duplicates, no more. Any further loss would mean near-duplicates or
      conflicts had been removed.
    * The feature schema is unchanged: no policy drops or adds a column.
    """
    validate_policy(policy)

    if list(before.columns) != list(after.columns):
        raise PolicyError("a duplicate policy must not change the schema")

    before_conflicts = conflict_group_count(before)
    after_conflicts = conflict_group_count(after)
    if before_conflicts != after_conflicts:
        raise PolicyError(
            f"Decision 2 violated: conflicting-label groups changed from "
            f"{before_conflicts} to {after_conflicts} under policy {policy!r}."
        )

    if policy == DUPLICATE_POLICY_PRIMARY:
        if len(after) != len(before):
            raise PolicyError(
                f"Decision 1 violated: the primary track removed "
                f"{len(before) - len(after)} rows; it must remove none."
            )
        return

    expected_removed = int(before.duplicated(keep="first").sum())
    actually_removed = len(before) - len(after)
    if actually_removed != expected_removed:
        raise PolicyError(
            f"Decision 1 violated: the sensitivity track removed "
            f"{actually_removed} rows, but exactly {expected_removed} exact "
            "duplicates exist. Near-duplicates and conflicts must be retained."
        )


def assert_policies_match(source_policy: str, target_policy: str) -> None:
    """Guard for cross-project experiments (RQ5): one policy per transfer pair.

    Training on a primary-track source and testing on a sensitivity-track target
    would confound the transfer effect with the duplicate-policy effect - the two
    populations differ in size, class balance and module-size distribution. The
    comparison would then measure both at once and separate neither.
    """
    validate_policy(source_policy)
    validate_policy(target_policy)
    if source_policy != target_policy:
        raise PolicyError(
            "cross-project experiments must use one duplicate policy for both "
            f"source and target; got source={source_policy!r}, "
            f"target={target_policy!r}. Mixing tracks confounds the transfer "
            "effect with the duplicate-policy effect."
        )


def derived_path(dataset: str) -> Path:
    """Filesystem location of one derived sensitivity dataset."""
    return DERIVED_DIR / f"{dataset}_dedup.csv"


def policy_summary() -> dict[str, object]:
    """Compact record for embedding in experiment rows and model metadata."""
    return {
        "methodology_frozen_on": METHODOLOGY_FROZEN_ON,
        "methodology_frozen_against_commit": METHODOLOGY_FROZEN_AGAINST_COMMIT,
        "freeze_document": FREEZE_DOCUMENT,
        "duplicate_policies": list(DUPLICATE_POLICIES),
        "decisions": {d.number: d.title for d in DECISIONS},
    }
