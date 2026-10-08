"""Source-code metric extraction.

Deliberately empty at this stage. When implemented, this package will compute
the 21 canonical Halstead and McCabe metrics from source files, so a user can
submit code instead of typing numbers.

Whatever it computes must land in `sdp.datasets.CANONICAL_FEATURES` order and
in the same units the NASA/PROMISE datasets use: the fitted pipelines were
trained on those units and cannot tell a differently-scaled metric from a
differently-sized module.
"""

from __future__ import annotations

__all__: list[str] = []
