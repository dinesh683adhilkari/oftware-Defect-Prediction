"""Consistent logging for scripts and library code.

Every experiment script logs to the console *and* to ``reports/logs/``. The log
files are part of the audit trail: if a number appears in the research report,
there should be a log line showing the run that produced it.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from sdp.config import LOGS_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def utc_timestamp() -> str:
    """ISO-8601 UTC timestamp used for experiment records and log filenames."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_logger(
    name: str,
    *,
    level: int = logging.INFO,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Return a configured logger.

    Parameters
    ----------
    name:
        Logger name; use ``__name__`` from the calling module.
    level:
        Logging level for this logger.
    log_file:
        Optional filename (relative names are resolved inside
        ``reports/logs/``). When given, output is duplicated to that file.

    Notes
    -----
    Handlers are only attached once per logger name, so importing a module
    twice does not produce duplicated log lines. ``propagate`` is disabled to
    avoid double emission via the root logger, which third-party libraries
    sometimes configure.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console = logging.StreamHandler(stream=sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file is not None:
        path = Path(log_file)
        if not path.is_absolute():
            path = LOGS_DIR / path
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
