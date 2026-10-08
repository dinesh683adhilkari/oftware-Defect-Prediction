"""Application services.

Deliberately empty at this stage. Request handling currently lives in
`app.backend.main` and model access in `app.backend.predictor`; this package
exists for the orchestration that batch scoring and report generation will
need, so those do not accumulate inside the route handlers.
"""

from __future__ import annotations

__all__: list[str] = []
