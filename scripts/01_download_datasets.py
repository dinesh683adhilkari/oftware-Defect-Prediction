"""Phase 2, step 1: fetch the raw datasets and freeze them with checksums.

Writes into ``data/raw/`` and produces ``data/raw/MANIFEST.sha256``.

Guarantees
----------
* Files already present are **not** re-downloaded unless ``--force`` is given.
  ``data/raw`` is treated as immutable once populated; re-fetching would make it
  possible for an upstream change to silently alter the study's inputs.
* If a spec records an expected SHA-256, the downloaded bytes must match it or
  the run fails. Nothing is written to the manifest without being verified.
* Every file is fetched from a pinned, immutable URL (an OpenML file id, or a
  GitHub raw URL pinned to a commit SHA rather than to ``master``).

Usage
-----
    python scripts/01_download_datasets.py
    python scripts/01_download_datasets.py --force        # re-download everything
    python scripts/01_download_datasets.py --verify-only  # check existing files
"""

from __future__ import annotations

import argparse
import sys

import requests

from sdp.config import RAW_DATA_DIR
from sdp.datasets import (
    ALL_DATASETS,
    MANIFEST_PATH,
    DatasetSpec,
    read_manifest,
    sha256_of,
)
from sdp.logging_utils import get_logger, utc_timestamp

LOGGER = get_logger("sdp.download", log_file="01_download_datasets.log")

REQUEST_TIMEOUT = 120  # seconds


def download(spec: DatasetSpec, *, force: bool) -> tuple[str, str]:
    """Fetch one dataset. Returns ``(status, sha256)``."""
    if spec.path.is_file() and not force:
        return "cached", sha256_of(spec.path)

    LOGGER.info("GET %s", spec.url)
    response = requests.get(spec.url, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    payload = response.content

    if not payload.lstrip()[:1]:
        raise RuntimeError(f"{spec.name}: empty response from {spec.url}")

    # Written as bytes: re-encoding or newline translation would change the
    # checksum and break verification on other platforms.
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    spec.path.write_bytes(payload)

    checksum = sha256_of(spec.path)
    if spec.sha256 and checksum != spec.sha256:
        spec.path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{spec.name}: checksum mismatch, download discarded.\n"
            f"  expected {spec.sha256}\n  actual   {checksum}\n"
            f"  url      {spec.url}\n"
            "The upstream file has changed since this study was built."
        )
    return "downloaded", checksum


def write_manifest(checksums: dict[str, str]) -> None:
    """Write ``MANIFEST.sha256`` in the standard ``sha256sum`` format.

    Verifiable independently of this project, e.g.:
        cd data/raw && sha256sum -c MANIFEST.sha256
    """
    lines = [
        "# SHA-256 checksums of the frozen raw datasets.",
        "# Format: sha256sum. Verify with:  cd data/raw && sha256sum -c MANIFEST.sha256",
        f"# Generated: {utc_timestamp()}",
        "",
    ]
    lines += [f"{checksums[name]}  {name}" for name in sorted(checksums)]
    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    parser.add_argument("--verify-only", action="store_true",
                        help="verify existing files against the manifest, download nothing")
    args = parser.parse_args()

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        recorded = read_manifest()
        if not recorded:
            LOGGER.error("No manifest at %s - nothing to verify.", MANIFEST_PATH)
            return 1
        failures = 0
        for filename, expected in sorted(recorded.items()):
            path = RAW_DATA_DIR / filename
            if not path.is_file():
                LOGGER.error("  %-14s MISSING", filename)
                failures += 1
                continue
            actual = sha256_of(path)
            if actual == expected:
                LOGGER.info("  %-14s OK   %s", filename, actual[:16])
            else:
                LOGGER.error("  %-14s FAIL expected %s got %s",
                             filename, expected[:16], actual[:16])
                failures += 1
        LOGGER.info("Verified %d file(s), %d failure(s).", len(recorded), failures)
        return 1 if failures else 0

    checksums: dict[str, str] = {}
    failures = 0
    for spec in ALL_DATASETS:
        try:
            status, checksum = download(spec, force=args.force)
        except Exception as exc:  # noqa: BLE001 - report and continue, never hide
            LOGGER.error("%-8s FAILED: %s", spec.name, exc)
            failures += 1
            continue
        checksums[spec.filename] = checksum
        LOGGER.info("%-8s %-11s %8d bytes  sha256=%s  [%s]",
                    spec.name, status, spec.path.stat().st_size, checksum[:16], spec.role)

    if checksums:
        write_manifest(checksums)
        LOGGER.info("Manifest written -> %s (%d entries)", MANIFEST_PATH, len(checksums))

    if failures:
        LOGGER.error("%d dataset(s) failed to download.", failures)
        return 1

    LOGGER.info("All %d dataset files present and checksummed.", len(checksums))
    LOGGER.info("data/raw is now FROZEN - do not edit these files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
