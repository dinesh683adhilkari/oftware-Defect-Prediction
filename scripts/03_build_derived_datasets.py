"""Methodology freeze: build the derived datasets for the sensitivity track.

Implements Decision 1 (dual-track duplicate policy). For each of the five
primary datasets, writes an exact-duplicate-removed copy under
``data/interim/sensitivity_dedup/`` together with a provenance record showing
precisely how it was produced.

Guarantees
----------
* ``data/raw`` is read-only here. Its checksums are verified before and after,
  and the run fails if any byte changed.
* Only *exact* duplicates are removed - rows identical in all 21 features **and**
  the label. Conflicting-label groups survive as one row per label, and
  near-duplicates are untouched (Decisions 1 and 2). This is asserted by
  ``sdp.policy.assert_policy_invariants`` for every dataset, so a violation stops
  the run rather than producing quietly wrong data.
* The output is deterministic: ``drop_duplicates(keep="first")`` on a frame whose
  row order is fixed by the source file. No randomness is involved, so no seed is
  needed; the seed is recorded anyway for completeness.

The D'' variants are deliberately not processed: they already contain zero
duplicate rows (Phase 3, section 1), so a de-duplicated copy would be identical.

Usage
-----
    python scripts/03_build_derived_datasets.py
    python scripts/03_build_derived_datasets.py --verify-only
"""

from __future__ import annotations

import argparse
import json
import platform
import sys

import pandas as pd

import sdp
from sdp.config import RANDOM_SEED, TABLES_DIR, TARGET_COLUMN, ensure_directories
from sdp.datasets import PRIMARY_DATASETS, load_dataset, sha256_of, verify_manifest
from sdp.logging_utils import get_logger, utc_timestamp
from sdp.policy import (
    DERIVED_DIR,
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
    METHODOLOGY_FROZEN_AGAINST_COMMIT,
    METHODOLOGY_FROZEN_ON,
    apply_duplicate_policy,
    assert_policy_invariants,
    conflict_group_count,
    derived_path,
    policy_summary,
    removed_row_indices,
)

LOGGER = get_logger("sdp.derived", log_file="03_build_derived_datasets.log")

PROVENANCE_PATH = DERIVED_DIR / "PROVENANCE.json"
MANIFEST_PATH = DERIVED_DIR / "MANIFEST.sha256"


def build_one(spec) -> tuple[pd.DataFrame, dict[str, object]]:
    """Derive one sensitivity dataset and describe exactly how it was made."""
    source = load_dataset(spec)                      # checksum-verified read
    derived = apply_duplicate_policy(source, DUPLICATE_POLICY_SENSITIVITY)

    # Fail loudly rather than emit data that breaches a frozen decision.
    assert_policy_invariants(source, derived, DUPLICATE_POLICY_SENSITIVITY)

    dropped = removed_row_indices(source, DUPLICATE_POLICY_SENSITIVITY)
    out_path = derived_path(spec.name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # lineterminator is pinned so the checksum does not depend on the platform's
    # newline convention - the same failure mode .gitattributes guards for raw.
    derived.to_csv(out_path, index=False, lineterminator="\n")

    record = {
        "dataset": spec.name,
        "derived_file": out_path.name,
        "derived_sha256": sha256_of(out_path),
        "source_file": spec.filename,
        "source_sha256": spec.sha256,
        "source_url": spec.url,
        "transformation": "pandas.DataFrame.drop_duplicates(keep='first')",
        "transformation_scope": (
            "all 21 canonical features AND the target column; a row is removed "
            "only if an earlier row is identical in every one of them"
        ),
        "policy": DUPLICATE_POLICY_SENSITIVITY,
        "rows_before": int(len(source)),
        "rows_after": int(len(derived)),
        "rows_removed": int(len(source) - len(derived)),
        "pct_rows_removed": round(100.0 * (len(source) - len(derived)) / len(source), 4),
        "defective_before": int(source[TARGET_COLUMN].sum()),
        "defective_after": int(derived[TARGET_COLUMN].sum()),
        "defect_pct_before": round(100.0 * source[TARGET_COLUMN].mean(), 4),
        "defect_pct_after": round(100.0 * derived[TARGET_COLUMN].mean(), 4),
        "conflict_groups_before": conflict_group_count(source),
        "conflict_groups_after": conflict_group_count(derived),
        "rows_with_missing_before": int(source.isna().any(axis=1).sum()),
        "rows_with_missing_after": int(derived.isna().any(axis=1).sum()),
        "n_removed_row_indices_recorded": len(dropped),
        "removed_row_indices": dropped,
    }
    return derived, record


def write_manifest(records: list[dict[str, object]]) -> None:
    """sha256sum-format manifest, verifiable without this project."""
    lines = [
        "# SHA-256 checksums of the DERIVED sensitivity-track datasets.",
        "# These files are regenerable: python scripts/03_build_derived_datasets.py",
        "# Source data lives in data/raw and is never modified.",
        f"# Generated: {utc_timestamp()}",
        "",
    ]
    lines += [f"{r['derived_sha256']}  {r['derived_file']}" for r in records]
    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify() -> int:
    """Recompute the derived checksums and compare with the manifest."""
    if not MANIFEST_PATH.is_file():
        LOGGER.error("No derived manifest at %s. Run without --verify-only first.",
                     MANIFEST_PATH)
        return 1
    failures = 0
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, _, filename = line.partition("  ")
        path = DERIVED_DIR / filename.strip()
        if not path.is_file():
            LOGGER.error("  %-18s MISSING", filename)
            failures += 1
            continue
        actual = sha256_of(path)
        if actual == expected.strip():
            LOGGER.info("  %-18s OK   %s", filename, actual[:16])
        else:
            LOGGER.error("  %-18s FAIL expected %s got %s", filename,
                         expected[:16], actual[:16])
            failures += 1
    LOGGER.info("Derived datasets: %d failure(s).", failures)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="check existing derived files against their manifest")
    args = parser.parse_args()

    ensure_directories()
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        return verify()

    LOGGER.info("Methodology frozen on %s against commit %s",
                METHODOLOGY_FROZEN_ON, METHODOLOGY_FROZEN_AGAINST_COMMIT[:7])

    # --- raw data must be pristine before we read it ----------------------
    before = verify_manifest()
    if not before or not all(before.values()):
        LOGGER.error("Raw data failed checksum verification; refusing to proceed.")
        return 1
    LOGGER.info("data/raw verified before build (%d files).", len(before))

    records: list[dict[str, object]] = []
    for spec in PRIMARY_DATASETS:
        _, record = build_one(spec)
        records.append(record)
        # Percentages are recomputed from the counts rather than reused from the
        # 4-dp record: formatting an already-rounded value rounds twice, which
        # made CM1 print 9.51% where every other document says 9.50%.
        LOGGER.info(
            "%-4s  %6d -> %6d rows (-%5.2f%%)  defect %5.2f%% -> %5.2f%%  "
            "conflicts %d -> %d  sha256=%s",
            record["dataset"], record["rows_before"], record["rows_after"],
            100.0 * record["rows_removed"] / record["rows_before"],
            100.0 * record["defective_before"] / record["rows_before"],
            100.0 * record["defective_after"] / record["rows_after"],
            record["conflict_groups_before"], record["conflict_groups_after"],
            str(record["derived_sha256"])[:16],
        )

    # --- and pristine afterwards -------------------------------------------
    after = verify_manifest()
    if not all(after.values()):
        LOGGER.error("data/raw CHANGED during the build. This must never happen.")
        return 1
    LOGGER.info("data/raw verified after build (%d files) - unchanged.", len(after))

    write_manifest(records)

    provenance = {
        "generated_at_utc": utc_timestamp(),
        "generator": "scripts/03_build_derived_datasets.py",
        "sdp_version": sdp.__version__,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "random_seed": RANDOM_SEED,
        "randomness_used": False,
        "policy": policy_summary(),
        "primary_track": {
            "policy": DUPLICATE_POLICY_PRIMARY,
            "materialised": False,
            "note": (
                "The primary track is the unmodified data in data/raw, loaded "
                "through sdp.datasets.load_dataset. It is deliberately not copied "
                "here: a second copy could drift from the source it claims to be."
            ),
        },
        "sensitivity_track": {
            "policy": DUPLICATE_POLICY_SENSITIVITY,
            "materialised": True,
            "directory": str(DERIVED_DIR.relative_to(DERIVED_DIR.parents[2])),
            "datasets": records,
        },
        "retained_by_decision": {
            "conflicting_label_groups": "Decision 2 - retained in both tracks",
            "near_duplicates": "Decision 1 - retained in both tracks",
            "jm1_missing_values": "Decision 4 - retained; imputation is pipeline-internal",
            "pc1_loc_zero_rows": "Decision 5 - retained",
            "statistical_outliers": "Decision 6 - retained",
        },
    }
    PROVENANCE_PATH.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    summary = pd.DataFrame([{k: v for k, v in r.items()
                             if k != "removed_row_indices"} for r in records])
    summary.to_csv(TABLES_DIR / "derived_datasets.csv", index=False)

    LOGGER.info("Wrote %d derived datasets -> %s", len(records), DERIVED_DIR)
    LOGGER.info("Provenance -> %s", PROVENANCE_PATH)
    LOGGER.info("Manifest   -> %s", MANIFEST_PATH)
    LOGGER.info("Summary    -> %s", TABLES_DIR / "derived_datasets.csv")
    LOGGER.info("Conflicting-label groups preserved in every dataset (Decision 2).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
