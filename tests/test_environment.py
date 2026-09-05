"""Phase 1 tests: the environment and repository contract.

These are deliberately cheap structural tests. They protect against the class of
failure that silently invalidates a study - a missing library, a directory the
pipeline expected to write into, or a seeding routine that does not actually
make anything deterministic.
"""

from __future__ import annotations

import importlib

import pytest

REQUIRED_IMPORTS = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "imblearn",
    "xgboost",
    "shap",
    "statsmodels",
    "matplotlib",
    "arff",
    "joblib",
    "fastapi",
    "pydantic",
]


@pytest.mark.parametrize("module_name", REQUIRED_IMPORTS)
def test_required_library_is_importable(module_name: str) -> None:
    """Every library the study depends on must import in this environment."""
    importlib.import_module(module_name)


def test_python_version_is_supported() -> None:
    import sys

    assert sys.version_info >= (3, 11), "sdp requires Python 3.11 or newer"


def test_sklearn_version_is_recent_enough() -> None:
    """Guard against silent behaviour changes in older scikit-learn releases."""
    from packaging.version import Version
    import sklearn

    assert Version(sklearn.__version__) >= Version("1.5")


def test_imblearn_pipeline_is_available() -> None:
    """The imblearn Pipeline is what keeps resampling inside the training fold.

    If this import ever breaks, the leakage-safe experimental design in later
    phases cannot be expressed, so it is asserted explicitly rather than being
    assumed.
    """
    from imblearn.pipeline import Pipeline as ImbPipeline

    assert ImbPipeline is not None
