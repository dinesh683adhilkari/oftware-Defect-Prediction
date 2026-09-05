"""Phase 2 tests: provenance, schema integrity and label mapping.

These tests are the guard rail around the single most damaging class of error in
a cross-dataset study: quietly loading data that is not what you think it is.
"""

from __future__ import annotations

import pytest

from sdp.config import TARGET_COLUMN
from sdp.datasets import (
    ALL_DATASETS,
    CANONICAL_FEATURES,
    FEATURE_DESCRIPTIONS,
    MDP_TO_CANONICAL,
    PRIMARY_DATASETS,
    DatasetSpec,
    SchemaError,
    load_dataset,
    load_raw_arff,
    sha256_of,
    verify_manifest,
)

pytestmark = pytest.mark.requires_data

PRIMARY_IDS = [s.name for s in PRIMARY_DATASETS]


# ---------------------------------------------------------------------------
# Schema declarations (no file access)
# ---------------------------------------------------------------------------
def test_canonical_schema_is_21_unique_features() -> None:
    assert len(CANONICAL_FEATURES) == 21
    assert len(set(CANONICAL_FEATURES)) == 21


def test_every_feature_is_documented() -> None:
    """Figures and the report rely on these descriptions being complete."""
    assert set(FEATURE_DESCRIPTIONS) == set(CANONICAL_FEATURES)


def test_mdp_mapping_is_a_bijection_onto_the_canonical_schema() -> None:
    """The MDP-to-PROMISE name mapping must cover all 21 metrics, 1:1."""
    assert len(MDP_TO_CANONICAL) == 21
    assert set(MDP_TO_CANONICAL.values()) == set(CANONICAL_FEATURES)


def test_every_spec_declares_disjoint_label_values() -> None:
    for spec in ALL_DATASETS:
        assert set(spec.positive_values).isdisjoint(spec.negative_values), spec.name


def test_every_spec_has_a_recorded_checksum() -> None:
    """An unpinned dataset cannot be part of a reproducible study."""
    for spec in ALL_DATASETS:
        assert len(spec.sha256) == 64, f"{spec.name} has no recorded SHA-256"


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def test_raw_files_match_the_manifest() -> None:
    results = verify_manifest()
    assert results, "MANIFEST.sha256 is missing - run scripts/01_download_datasets.py"
    failed = [name for name, ok in results.items() if not ok]
    assert not failed, f"checksum mismatch: {failed}"


@pytest.mark.parametrize("spec", PRIMARY_DATASETS, ids=PRIMARY_IDS)
def test_loading_does_not_modify_the_raw_file(spec: DatasetSpec) -> None:
    """data/raw is immutable; loading must be a pure read."""
    before = sha256_of(spec.path)
    load_dataset(spec)
    assert sha256_of(spec.path) == before


# ---------------------------------------------------------------------------
# Loading onto the canonical schema
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("spec", PRIMARY_DATASETS, ids=PRIMARY_IDS)
def test_dataset_loads_onto_the_canonical_schema(spec: DatasetSpec) -> None:
    df = load_dataset(spec)
    assert list(df.columns) == list(CANONICAL_FEATURES) + [TARGET_COLUMN]
    assert len(df) > 0
    assert all(str(t) == "float64" for t in df[list(CANONICAL_FEATURES)].dtypes)


@pytest.mark.parametrize("spec", PRIMARY_DATASETS, ids=PRIMARY_IDS)
def test_target_is_binary_and_both_classes_present(spec: DatasetSpec) -> None:
    y = load_dataset(spec)[TARGET_COLUMN]
    assert set(y.unique()) == {0, 1}, f"{spec.name}: target is not binary 0/1"
    assert y.sum() > 0 and (1 - y).sum() > 0


@pytest.mark.parametrize("spec", PRIMARY_DATASETS, ids=PRIMARY_IDS)
def test_positive_class_is_the_minority(spec: DatasetSpec) -> None:
    """Defective modules are the minority everywhere here.

    If this ever fails, the label mapping has been inverted - which would flip
    the meaning of every recall and precision figure in the study.
    """
    y = load_dataset(spec)[TARGET_COLUMN]
    assert y.mean() < 0.5, f"{spec.name}: positive class is not the minority"


def test_all_primary_datasets_share_one_schema() -> None:
    """RQ5 cross-project transfer is only legitimate on an identical schema."""
    schemas = {s.name: tuple(load_dataset(s).columns) for s in PRIMARY_DATASETS}
    assert len(set(schemas.values())) == 1, f"schemas differ: {schemas}"


@pytest.mark.parametrize("spec", PRIMARY_DATASETS, ids=PRIMARY_IDS)
def test_no_infinite_values(spec: DatasetSpec) -> None:
    import numpy as np

    X = load_dataset(spec)[list(CANONICAL_FEATURES)]
    assert not np.isinf(X.to_numpy(dtype="float64", na_value=np.nan)).any()


# ---------------------------------------------------------------------------
# The PC1 column-order hazard - regression test
# ---------------------------------------------------------------------------
def test_pc1_columns_are_mapped_by_name_not_position() -> None:
    """PC1 ships lOBlank and locCodeAndComment in the opposite order to the rest.

    Aligning the files positionally would silently transpose these two features
    for PC1 alone, corrupting every cross-project result involving it. This test
    compares the loaded values against the raw columns looked up *by name*.
    """
    spec = next(s for s in PRIMARY_DATASETS if s.name == "PC1")
    raw = load_raw_arff(spec.path)
    loaded = load_dataset(spec)

    raw_names = {c.strip().lower(): c for c in raw.columns}
    assert raw_names["lOBlank".lower()] in raw.columns
    assert (loaded["lOBlank"].to_numpy()
            == raw[raw_names["loblank"]].astype(float).to_numpy()).all()
    assert (loaded["lOCodeAndComment"].to_numpy()
            == raw[raw_names["loccodeandcomment"]].astype(float).to_numpy()).all()

    # And confirm the hazard is real, so this test cannot silently become vacuous:
    order = [c.strip().lower() for c in raw.columns]
    assert order.index("loccodeandcomment") < order.index("loblank"), (
        "PC1 no longer has the transposed column order this test guards against; "
        "re-check the raw file before relaxing the name-based mapping."
    )


# ---------------------------------------------------------------------------
# Failure behaviour: the loader must refuse to guess
# ---------------------------------------------------------------------------
def test_unexpected_label_value_raises() -> None:
    spec = PRIMARY_DATASETS[0]
    broken = DatasetSpec(
        **{**spec.__dict__, "positive_values": ("SOMETHING_ELSE",)}
    )
    with pytest.raises(SchemaError, match="unexpected label value"):
        load_dataset(broken)


def test_wrong_target_column_raises() -> None:
    spec = PRIMARY_DATASETS[0]
    broken = DatasetSpec(**{**spec.__dict__, "target_column": "not_a_column"})
    with pytest.raises(SchemaError, match="target column"):
        load_dataset(broken)


def test_checksum_mismatch_raises() -> None:
    spec = PRIMARY_DATASETS[0]
    broken = DatasetSpec(**{**spec.__dict__, "sha256": "0" * 64})
    with pytest.raises(SchemaError, match="checksum mismatch"):
        load_dataset(broken)
