"""Centralized logging configuration for the AI Cognitive Partner V2.

Configures application-wide logging with consistent format and level.
Modules should use ``logging.getLogger(__name__)`` and let this module
handle configuration once at application startup.
"""

import logging
import os
import sys
from typing import Optional


_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: Optional[str] = None,
    log_file: Optional[str] = None,
) -> None:
    """Configure application-wide logging.

    Called once from ``app.py`` during startup. Idempotent — subsequent
    calls are no-ops if logging is already configured.

    Args:
        level: Logging level name (DEBUG, INFO, WARNING, ERROR).
               Defaults to the ACP_LOG_LEVEL env var, then INFO.
        log_file: Optional file path for log output. Defaults to the
                  ACP_LOG_FILE env var, then no file handler.
    """
    root = logging.getLogger()

    # Avoid re-configuring if handlers already exist
    if root.handlers:
        return

    level_name = (
        level
        or os.getenv("ACP_LOG_LEVEL", "INFO")
    )
    level_value = getattr(logging, level_name.upper(), logging.INFO)
    root.setLevel(level_value)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # Optional file handler
    if log_file is None:
        log_file = os.getenv("ACP_LOG_FILE")
    if log_file:
        try:
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
        except OSError:
            # If we cannot open the log file, continue with console only.
            logging.getLogger(__name__).warning(
                "Could not open log file %s; logging to console only.",
                log_file,
            )


def get_logger(name: str) -> logging.Logger:
    """Return a logger for the given module name."""
    return logging.getLogger(name)
