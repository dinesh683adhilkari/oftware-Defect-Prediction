"""Dataset registry, provenance and canonical loading.

Sourcing decision (Phase 2)
---------------------------
The five requested datasets do not all exist in one place, and the two lineages
that carry them are not interchangeable:

* **PROMISE lineage** (mirrored on OpenML): JM1, KC1, KC2, PC1. Twenty-one
  McCabe/Halstead module metrics plus a binary target. CM1 is *not* on OpenML
  (IDs 1040-1075, the whole PROMISE upload batch, were enumerated; ``cm1_req``
  is a different dataset - requirements metrics, 89 rows - and is not a
  substitute).
* **NASA MDP lineage** (Shepperd et al.'s dataset site, mirrored by
  ``klainfo/NASADefectDataset``): CM1, JM1, KC1, PC1 - but *not* KC2, which was
  never part of the MDP release. CM1 and PC1 carry 40 metrics there; JM1 and KC1
  carry only the same 21.

The two lineages were verified to agree before being mixed. Restricting both to
the 21 shared metrics and comparing distinct rows gave, for every dataset that
exists in both:

    KC1: MDP distinct=1210, OpenML distinct=1212, in both=1210, only-MDP=0
    JM1: MDP distinct=8905, OpenML distinct=8912, in both=8905, only-MDP=0
    PC1: MDP distinct= 952, OpenML distinct= 954, in both= 952, only-MDP=0

i.e. the MDP rows are a strict subset of the PROMISE rows. Sourcing CM1 from the
MDP mirror and the rest from OpenML therefore yields one coherent 21-metric
schema across all five datasets, which is what makes the RQ5 cross-project
matrix legitimate rather than a forced merge.

Schema hazards this module exists to neutralise
-----------------------------------------------
1. **PC1's columns are in a different order.** Most files run
   ``... lOCode lOComment lOBlank locCodeAndComment uniq_Op ...`` but PC1 runs
   ``... lOCode lOComment locCodeAndComment lOBlank uniq_Op ...``. Aligning
   datasets by *position* would silently swap two features for PC1 alone. All
   mapping here is therefore by normalised **name**, and the loader asserts that
   every canonical feature was matched exactly once.
2. **Inconsistent spelling and case**: ``locCodeAndComment`` vs
   ``lOCodeAndComment``, ``iv(g)`` vs ``iv(G)``, lowercase vs uppercase Halstead
   columns.
3. **Four different target encodings**: ``defects{false,true}``,
   ``problems{no,yes}``, ``Defective{Y,N}``, ``label{Y,N}``. The raw label
   values are preserved in each spec so the mapping to {0,1} is auditable.

Nothing in this module modifies ``data/raw``. Loading is a pure read.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import arff
import pandas as pd

from sdp.config import RAW_DATA_DIR, TARGET_COLUMN

# ---------------------------------------------------------------------------
# Canonical feature schema: the 21 McCabe/Halstead metrics shared by all five
# datasets. Order is fixed here so every downstream matrix is comparable.
# ---------------------------------------------------------------------------
CANONICAL_FEATURES: tuple[str, ...] = (
    # McCabe complexity metrics
    "loc", "v(g)", "ev(g)", "iv(g)",
    # Halstead base and derived measures
    "n", "v", "l", "d", "i", "e", "b", "t",
    # line counts
    "lOCode", "lOComment", "lOBlank", "lOCodeAndComment",
    # Halstead operator/operand counts
    "uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd",
    # control flow
    "branchCount",
)

#: Human-readable meaning of each metric, for figures and the report.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "loc": "McCabe's line count of code",
    "v(g)": "McCabe cyclomatic complexity",
    "ev(g)": "McCabe essential complexity",
    "iv(g)": "McCabe design complexity",
    "n": "Halstead total operators + operands (program length)",
    "v": "Halstead volume",
    "l": "Halstead program level",
    "d": "Halstead difficulty",
    "i": "Halstead intelligence content",
    "e": "Halstead effort",
    "b": "Halstead delivered-bugs estimate",
    "t": "Halstead time estimator (seconds)",
    "lOCode": "Halstead line count of executable code",
    "lOComment": "Halstead count of comment lines",
    "lOBlank": "Halstead count of blank lines",
    "lOCodeAndComment": "Lines containing both code and comment",
    "uniq_Op": "Number of unique operators",
    "uniq_Opnd": "Number of unique operands",
    "total_Op": "Total number of operators",
    "total_Opnd": "Total number of operands",
    "branchCount": "Number of branches in the flow graph",
}

#: Spelling variants seen in the raw files, normalised (lower-cased) -> canonical.
#: Only genuine spelling/case variants belong here; nothing is renamed on a guess.
_NAME_ALIASES: dict[str, str] = {
    "loccodeandcomment": "lOCodeAndComment",   # jm1, kc1, pc1
    "locodeandcomment": "lOCodeAndComment",    # kc2
}

#: NASA MDP column names -> canonical PROMISE names (verified 1:1 in Phase 2).
MDP_TO_CANONICAL: dict[str, str] = {
    "LOC_TOTAL": "loc",
    "CYCLOMATIC_COMPLEXITY": "v(g)",
    "ESSENTIAL_COMPLEXITY": "ev(g)",
    "DESIGN_COMPLEXITY": "iv(g)",
    "HALSTEAD_LENGTH": "n",
    "HALSTEAD_VOLUME": "v",
    "HALSTEAD_LEVEL": "l",
    "HALSTEAD_DIFFICULTY": "d",
    "HALSTEAD_CONTENT": "i",
    "HALSTEAD_EFFORT": "e",
    "HALSTEAD_ERROR_EST": "b",
    "HALSTEAD_PROG_TIME": "t",
    "LOC_EXECUTABLE": "lOCode",
    "LOC_COMMENTS": "lOComment",
    "LOC_BLANK": "lOBlank",
    "LOC_CODE_AND_COMMENT": "lOCodeAndComment",
    "NUM_UNIQUE_OPERATORS": "uniq_Op",
    "NUM_UNIQUE_OPERANDS": "uniq_Opnd",
    "NUM_OPERATORS": "total_Op",
    "NUM_OPERANDS": "total_Opnd",
    "BRANCH_COUNT": "branchCount",
}


@dataclass(frozen=True)
class DatasetSpec:
    """Provenance and parsing rules for one dataset file.

    Attributes
    ----------
    lineage:
        ``"promise"`` (21 metrics, lower-case names) or ``"mdp"`` (NASA MDP
        names, possibly 40 metrics of which we keep the shared 21).
    positive_values / negative_values:
        The *raw* label strings, preserved verbatim so that the mapping to
        1 = defective / 0 = non-defective is documented rather than assumed.
    sha256:
        Expected checksum of the downloaded file. Empty string means "not yet
        recorded"; once recorded, verification happens on every load.
    """

    name: str
    filename: str
    url: str
    source: str
    lineage: str
    target_column: str
    positive_values: tuple[str, ...]
    negative_values: tuple[str, ...]
    sha256: str = ""
    role: str = "primary"          # "primary" | "sensitivity"
    notes: str = ""
    citation: str = ""

    @property
    def path(self) -> Path:
        return RAW_DATA_DIR / self.filename


# OpenML serves a stable file per (dataset, version) via an immutable file id.
_OPENML = "https://api.openml.org/data/v1/download/{file_id}/{name}.arff"

# The GitHub mirror is pinned to an exact commit, not to `master`, so that a
# future push to that repository cannot silently change our inputs.
_KLAINFO_COMMIT = "9a25ad697a4f3177ea541392e9ed21005d5f7aa1"
_KLAINFO = f"https://raw.githubusercontent.com/klainfo/NASADefectDataset/{_KLAINFO_COMMIT}"

_OPENML_CITE = (
    "Vanschoren, van Rijn, Bischl & Torgo (2013). OpenML: networked science in "
    "machine learning. SIGKDD Explorations 15(2), 49-60."
)
_KLAINFO_CITE = (
    "klainfo/NASADefectDataset (GitHub), described by its maintainer as a backup "
    "of the NASA defect datasets published by Shepperd et al."
)

#: Primary analysis set - all five datasets on the shared 21-metric schema.
PRIMARY_DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="CM1", filename="CM1.arff",
        url=f"{_KLAINFO}/OriginalData/MDP/CM1.arff",
        source="klainfo/NASADefectDataset @ 9a25ad6 - OriginalData/MDP/CM1.arff",
        lineage="mdp", target_column="Defective",
        positive_values=("Y",), negative_values=("N",),
        sha256="49a2724bd22c3c528edd9c52abc7f18e0741025aa6007ff4bfe8b2cf4cf5aac5",
        notes=(
            "Only verified source for CM1: OpenML does not host it. The MDP file "
            "carries 40 metrics; the 21 shared metrics are selected by name. Has "
            "505 rows, not the 498 frequently cited for the PROMISE variant - a "
            "difference between lineages, recorded rather than reconciled."
        ),
        citation=_KLAINFO_CITE,
    ),
    DatasetSpec(
        name="JM1", filename="JM1.arff",
        url=_OPENML.format(file_id=53936, name="jm1"),
        source="OpenML dataset id 1053 (jm1, version 1), file id 53936",
        lineage="promise", target_column="defects",
        positive_values=("true",), negative_values=("false",),
        sha256="8f3795e84e8755f1b21b4820c9f3286e60843d3f0a9751c595e0c47e786a7b52",
        notes="Largest dataset. Contains missing values ('?') in the raw file.",
        citation=_OPENML_CITE,
    ),
    DatasetSpec(
        name="KC1", filename="KC1.arff",
        url=_OPENML.format(file_id=53950, name="kc1"),
        source="OpenML dataset id 1067 (kc1, version 1), file id 53950",
        lineage="promise", target_column="defects",
        positive_values=("true",), negative_values=("false",),
        sha256="fe0ea9ab3977bf3d2411dc72eefed2462ef4bf750a77668bdcf2acbb351c521d",
        notes="Highest duplicate-row rate of the five.",
        citation=_OPENML_CITE,
    ),
    DatasetSpec(
        name="KC2", filename="KC2.arff",
        url=_OPENML.format(file_id=53946, name="kc2"),
        source="OpenML dataset id 1063 (kc2, version 1), file id 53946",
        lineage="promise", target_column="problems",
        positive_values=("yes",), negative_values=("no",),
        sha256="832b27ed0b34faddd8d4b3c23cdc65e5118bd7694f016b449f3d0b70c8575fd5",
        notes=(
            "PROMISE lineage only - KC2 has no NASA MDP counterpart and hence no "
            "Shepperd cleaned variant, so it is absent from the sensitivity set."
        ),
        citation=_OPENML_CITE,
    ),
    DatasetSpec(
        name="PC1", filename="PC1.arff",
        url=_OPENML.format(file_id=53951, name="pc1"),
        source="OpenML dataset id 1068 (pc1, version 1), file id 53951",
        lineage="promise", target_column="defects",
        positive_values=("true",), negative_values=("false",),
        sha256="a22470def91454aa442e54104e2856c53725e8c9108bdfaac867504982483f97",
        notes=(
            "Column ORDER differs from the other files (lOBlank and "
            "locCodeAndComment are transposed) and several names are upper-cased. "
            "Handled by name-based mapping; never align these files positionally."
        ),
        citation=_OPENML_CITE,
    ),
)

#: Recorded checksums for the generated sensitivity specs.
_D2_SHA256: dict[str, str] = {
    "CM1_D2.arff": "870f523699f25bb78c1b6dab73961be8380cd73f3fd41fefe961c65048876a79",
    "JM1_D2.arff": "579060380b8d8cb1d9d9414ebf2eb742c9c90faf491ff1182e2c15bb2aaac022",
    "KC1_D2.arff": "5cea7a3e02ff9954a74b3ef29ad895afaacff82a8c9cf63c8b90023d497a4ca8",
    "PC1_D2.arff": "9d1dd98f7f121206813cc0be4fcbc9fe4502ca42cca882e697bb300109046f21",
}

#: Sensitivity set - Shepperd et al.'s cleaned "D''" variants, used later to test
#: whether conclusions survive an independent, published cleaning procedure.
#: KC2 has no counterpart here, so this set covers four of the five datasets.
SENSITIVITY_DATASETS: tuple[DatasetSpec, ...] = tuple(
    DatasetSpec(
        name=f"{ds}_D2", filename=f"{ds}_D2.arff",
        url=f"{_KLAINFO}/CleanedData/MDP/D%27%27/{ds}.arff",
        source=f"klainfo/NASADefectDataset @ 9a25ad6 - CleanedData/MDP/D''/{ds}.arff",
        lineage="mdp",
        target_column="",           # resolved at load time: "Defective" or "label"
        positive_values=("Y",), negative_values=("N",),
        sha256=_D2_SHA256[f"{ds}_D2.arff"],
        role="sensitivity",
        notes="Shepperd et al. cleaned variant D''. Not used in the primary analysis.",
        citation=_KLAINFO_CITE,
    )
    for ds in ("CM1", "JM1", "KC1", "PC1")
)

ALL_DATASETS: tuple[DatasetSpec, ...] = PRIMARY_DATASETS + SENSITIVITY_DATASETS

DATASETS_BY_NAME: dict[str, DatasetSpec] = {d.name: d for d in ALL_DATASETS}

MANIFEST_PATH: Path = RAW_DATA_DIR / "MANIFEST.sha256"


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------
def sha256_of(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, read in binary so line endings cannot alter the digest."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path = MANIFEST_PATH) -> dict[str, str]:
    """Parse ``MANIFEST.sha256`` into ``{filename: checksum}``."""
    if not path.is_file():
        return {}
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        checksum, _, filename = line.partition("  ")
        entries[filename.strip()] = checksum.strip()
    return entries


def verify_manifest(path: Path = MANIFEST_PATH) -> dict[str, bool]:
    """Recompute every checksum in the manifest. Returns ``{filename: matches}``."""
    results: dict[str, bool] = {}
    for filename, expected in read_manifest(path).items():
        file_path = RAW_DATA_DIR / filename
        results[filename] = file_path.is_file() and sha256_of(file_path) == expected
    return results


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
class SchemaError(RuntimeError):
    """Raised when a raw file does not match its recorded schema.

    Deliberately fatal. A dataset that does not parse as expected must stop the
    pipeline so the discrepancy can be investigated, rather than being coerced
    into something that merely looks plausible.
    """


def load_raw_arff(path: Path) -> pd.DataFrame:
    """Read an ARFF file verbatim into a DataFrame. No renaming, no coercion."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/01_download_datasets.py"
        )
    with open(path, encoding="utf-8", errors="strict") as fh:
        parsed = arff.load(fh)
    columns = [attr[0].strip() for attr in parsed["attributes"]]
    return pd.DataFrame(parsed["data"], columns=columns)


def _canonical_rename_map(columns: list[str], lineage: str) -> dict[str, str]:
    """Map raw column names onto canonical names, by NAME and never by position."""
    if lineage == "mdp":
        return {c: MDP_TO_CANONICAL[c] for c in columns if c in MDP_TO_CANONICAL}

    lower_to_canonical = {c.lower(): c for c in CANONICAL_FEATURES}
    mapping: dict[str, str] = {}
    for column in columns:
        key = column.strip().lower()
        canonical = _NAME_ALIASES.get(key) or lower_to_canonical.get(key)
        if canonical is not None:
            mapping[column] = canonical
    return mapping


def load_dataset(spec: DatasetSpec | str, *, verify_checksum: bool = True) -> pd.DataFrame:
    """Load one dataset onto the canonical schema.

    Returns a DataFrame with the 21 canonical feature columns (float64) plus
    ``defective`` in {0, 1}, where 1 = defective.

    The raw file is never modified. Missing values are left as NaN: imputation is
    a modelling decision belonging to the preprocessing pipeline (Phase 4), where
    it can be fitted on training folds only.
    """
    if isinstance(spec, str):
        spec = DATASETS_BY_NAME[spec]

    if verify_checksum and spec.sha256:
        actual = sha256_of(spec.path)
        if actual != spec.sha256:
            raise SchemaError(
                f"{spec.name}: checksum mismatch for {spec.path.name}.\n"
                f"  expected {spec.sha256}\n  actual   {actual}\n"
                "The raw file differs from the one this study was built on."
            )

    raw = load_raw_arff(spec.path)

    # --- target ------------------------------------------------------------
    # The D'' files use either "Defective" or "label"; resolve by inspection
    # rather than by assuming a name.
    target_column = spec.target_column or raw.columns[-1]
    if target_column not in raw.columns:
        raise SchemaError(
            f"{spec.name}: target column {target_column!r} not present. "
            f"Columns are: {list(raw.columns)}"
        )

    label_map = {v: 1 for v in spec.positive_values}
    label_map.update({v: 0 for v in spec.negative_values})
    raw_labels = raw[target_column].astype(str).str.strip()
    unknown = sorted(set(raw_labels) - set(label_map))
    if unknown:
        raise SchemaError(
            f"{spec.name}: unexpected label value(s) {unknown} in column "
            f"{target_column!r}; expected {sorted(label_map)}. Refusing to guess."
        )
    target = raw_labels.map(label_map).astype("int8")

    # --- features ----------------------------------------------------------
    rename_map = _canonical_rename_map(
        [c for c in raw.columns if c != target_column], spec.lineage
    )
    matched = set(rename_map.values())
    missing = [f for f in CANONICAL_FEATURES if f not in matched]
    if missing:
        raise SchemaError(
            f"{spec.name}: canonical feature(s) not found in {spec.path.name}: "
            f"{missing}. Raw columns: {list(raw.columns)}"
        )
    if len(matched) != len(rename_map):
        raise SchemaError(
            f"{spec.name}: two raw columns mapped to the same canonical name."
        )

    features = raw.rename(columns=rename_map)[list(CANONICAL_FEATURES)]
    # Coercing with errors="coerce" would silently turn a malformed value into
    # NaN, so the conversion is strict and any failure surfaces as a SchemaError.
    try:
        features = features.astype("float64")
    except (ValueError, TypeError) as exc:
        raise SchemaError(
            f"{spec.name}: non-numeric value in a metric column: {exc}"
        ) from exc

    out = features.copy()
    out[TARGET_COLUMN] = target.to_numpy()
    return out


def load_all(role: str = "primary") -> dict[str, pd.DataFrame]:
    """Load every dataset with the given role, keyed by dataset name."""
    return {s.name: load_dataset(s) for s in ALL_DATASETS if s.role == role}
