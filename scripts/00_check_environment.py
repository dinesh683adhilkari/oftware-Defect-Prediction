"""Phase 1 verification: record the actual runtime environment.

Writes ``reports/environment.json`` and prints a human-readable summary.

Why this exists
---------------
The study's results are conditional on the software environment that produced
them. Recording it as a machine-readable artefact - rather than asserting it in
prose - means a reviewer can diff their environment against ours when a number
fails to reproduce. Nothing here is aspirational: every version string is read
from the interpreter at run time, and libraries that are missing are reported as
missing rather than assumed present.

Usage
-----
    python scripts/00_check_environment.py
"""

from __future__ import annotations

import importlib
import importlib.metadata as importlib_metadata
import json
import platform
import sys

from sdp import __version__ as sdp_version
from sdp.config import (
    CV_N_SPLITS,
    PRIMARY_METRIC,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_SIZE,
    WRITABLE_DIRS,
    ensure_directories,
)
from sdp.logging_utils import get_logger, utc_timestamp
from sdp.seeds import set_global_seed

LOGGER = get_logger("sdp.env_check", log_file="00_check_environment.log")

# (import name, distribution name) - these differ for several packages.
REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("imblearn", "imbalanced-learn"),
    ("xgboost", "xgboost"),
    ("shap", "shap"),
    ("statsmodels", "statsmodels"),
    ("matplotlib", "matplotlib"),
    ("arff", "liac-arff"),
    ("joblib", "joblib"),
    ("requests", "requests"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("pytest", "pytest"),
    ("httpx", "httpx"),
]


def probe_package(import_name: str, dist_name: str) -> dict[str, object]:
    """Attempt to import a package and resolve its installed version."""
    record: dict[str, object] = {"distribution": dist_name, "import_name": import_name}
    try:
        importlib.import_module(import_name)
    except Exception as exc:  # noqa: BLE001 - we want the failure reason verbatim
        record["installed"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    record["installed"] = True
    try:
        record["version"] = importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        record["version"] = "unknown (imported, but no distribution metadata)"
    return record


def determinism_self_check() -> dict[str, object]:
    """Verify that re-seeding reproduces an identical random draw."""
    import numpy as np

    set_global_seed(RANDOM_SEED)
    first = np.random.rand(5).tolist()
    set_global_seed(RANDOM_SEED)
    second = np.random.rand(5).tolist()
    return {"seed": RANDOM_SEED, "reproducible": first == second, "draw": first}


def main() -> int:
    ensure_directories()
    set_global_seed()

    packages = {name: probe_package(name, dist) for name, dist in REQUIRED_PACKAGES}
    missing = sorted(n for n, r in packages.items() if not r["installed"])

    manifest: dict[str, object] = {
        "generated_at_utc": utc_timestamp(),
        "sdp_version": sdp_version,
        "project_root": str(PROJECT_ROOT),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "protocol": {
            "random_seed": RANDOM_SEED,
            "test_size": TEST_SIZE,
            "cv_n_splits": CV_N_SPLITS,
            "primary_metric": PRIMARY_METRIC,
        },
        "packages": packages,
        "missing_packages": missing,
        "determinism_check": determinism_self_check(),
        "directories": {str(d.relative_to(PROJECT_ROOT)): d.is_dir() for d in WRITABLE_DIRS},
    }

    out_path = REPORTS_DIR / "environment.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    LOGGER.info("Python %s (%s)", manifest["python"]["version"], sys.executable)
    LOGGER.info("Platform: %s %s / %s", platform.system(), platform.release(), platform.machine())
    LOGGER.info("--- package versions ---")
    for name, record in packages.items():
        if record["installed"]:
            LOGGER.info("  %-14s %s", record["distribution"], record.get("version"))
        else:
            LOGGER.error("  %-14s MISSING (%s)", record["distribution"], record.get("error"))

    check = manifest["determinism_check"]
    LOGGER.info("Determinism check with seed=%s: %s", check["seed"], check["reproducible"])
    LOGGER.info("Wrote environment manifest -> %s", out_path)

    if missing:
        LOGGER.error("Environment INCOMPLETE. Missing: %s", ", ".join(missing))
        return 1
    if not check["reproducible"]:
        LOGGER.error("Determinism check FAILED - seeding is not working as expected.")
        return 1

    LOGGER.info("Environment OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
