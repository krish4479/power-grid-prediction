"""Project-wide logging configuration.

Importing :func:`get_logger` gives every module a consistently formatted,
timestamped logger. Log level is controlled by the ``LOG_LEVEL`` env var
(default ``INFO``).
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional


_CONFIGURED: bool = False


def _configure_root(level: Optional[str] = None) -> None:
    """Install a single stream handler on the root logger.

    Args:
        level: Optional explicit level ("DEBUG", "INFO", ...).
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    lvl = level or os.environ.get("LOG_LEVEL", "INFO")
    root = logging.getLogger()
    root.setLevel(lvl)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s %(name)-28s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root.addHandler(handler)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured :class:`logging.Logger` for ``name``.

    Args:
        name: The module-style dotted name (typically ``__name__``).

    Returns:
        A ready-to-use logger instance.
    """
    _configure_root()
    return logging.getLogger(name)
