"""Determinism helpers.

Scope and honesty note
----------------------
Seeding makes the *stochastic algorithmic choices* of this project reproducible
(train/test splits, fold assignment, bootstrap resampling, SMOTE neighbour
selection, tree feature subsampling, randomised search sampling).

It does NOT make results bit-identical across different machines, BLAS builds,
or library versions: floating-point reduction order in multi-threaded BLAS is
not deterministic in general. This is why requirements.lock.txt pins exact
versions and why scripts/00_check_environment.py records the actual environment
alongside the results. Reported figures should be read as reproducible to the
precision stated in the report, not as bit-exact constants.
"""

from __future__ import annotations

import os
import random

import numpy as np

from sdp.config import RANDOM_SEED


def set_global_seed(seed: int = RANDOM_SEED) -> int:
    """Seed Python's ``random`` and NumPy's legacy global RNG.

    Parameters
    ----------
    seed:
        Seed value. Defaults to :data:`sdp.config.RANDOM_SEED`.

    Returns
    -------
    int
        The seed that was applied, so callers can log it.

    Notes
    -----
    ``PYTHONHASHSEED`` is set for completeness, but note that it only takes
    effect for *child* processes started after this call - the hash seed of the
    already-running interpreter cannot be changed. No result in this study
    depends on string hash ordering.

    Seeding the global RNG is a convenience for exploratory work. Experiment
    code should still pass an explicit ``random_state`` to every estimator,
    splitter and resampler, because scikit-learn objects that receive
    ``random_state=None`` consume the global RNG and therefore become dependent
    on call order - a subtle source of irreproducibility.
    """
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    return seed


def new_rng(seed: int = RANDOM_SEED) -> np.random.Generator:
    """Return a fresh NumPy ``Generator``.

    Preferred over the legacy global RNG for anything that needs independent,
    explicitly-owned randomness (e.g. bootstrap confidence intervals), because
    it cannot be perturbed by unrelated code elsewhere in the process.
    """
    return np.random.default_rng(seed)
