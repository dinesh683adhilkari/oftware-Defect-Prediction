"""Phase 1 tests: configuration, filesystem contract and determinism."""

from __future__ import annotations

import numpy as np

from sdp import config
from sdp.seeds import new_rng, set_global_seed


def test_project_root_resolves_to_repository_root() -> None:
    """PROJECT_ROOT must point at the directory containing pyproject.toml."""
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()
    assert (config.PROJECT_ROOT / "src" / "sdp" / "config.py").is_file()


def test_expected_directories_exist() -> None:
    config.ensure_directories()
    for directory in config.WRITABLE_DIRS:
        assert directory.is_dir(), f"missing directory: {directory}"
    assert config.RAW_DATA_DIR.is_dir(), "data/raw must exist before ingestion"


def test_protocol_constants_are_sane() -> None:
    """Cheap guards against a typo silently changing the experimental protocol."""
    assert 0.0 < config.TEST_SIZE < 0.5
    assert config.CV_N_SPLITS >= 3
    assert config.RANDOM_SEED is not None
    assert config.POSITIVE_LABEL == 1
    assert config.NEGATIVE_LABEL == 0


def test_primary_metric_is_not_accuracy() -> None:
    """The datasets are imbalanced; accuracy must never be the selection metric.

    A majority-class classifier scores >90% accuracy on several of these
    datasets while detecting zero defective modules. Encoding that as a test
    makes the methodological commitment enforceable rather than aspirational.
    """
    assert config.PRIMARY_METRIC != "accuracy"


def test_set_global_seed_is_reproducible() -> None:
    set_global_seed(config.RANDOM_SEED)
    first = np.random.rand(10)
    set_global_seed(config.RANDOM_SEED)
    second = np.random.rand(10)
    np.testing.assert_array_equal(first, second)


def test_new_rng_is_independent_of_global_state() -> None:
    """An explicitly-owned Generator must not be perturbed by other code."""
    rng = new_rng(config.RANDOM_SEED)
    expected = rng.random(5)

    np.random.seed(999)          # unrelated code disturbing the global RNG
    _ = np.random.rand(100)

    rng2 = new_rng(config.RANDOM_SEED)
    np.testing.assert_array_equal(expected, rng2.random(5))
