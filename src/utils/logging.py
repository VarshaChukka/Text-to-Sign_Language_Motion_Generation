"""
signmotionai.utils.logging
===========================
Structured logging infrastructure for SignMotionAI.

Provides a factory function ``get_logger`` that returns a consistently
configured ``logging.Logger`` with:

  - Console output (human-readable, colour-coded by level)
  - Rotating file output (plain-text or JSON, depending on config)
  - Optional context enrichment (experiment name, training phase, step)

Design principles
-----------------
- Built entirely on Python's stdlib ``logging`` — no third-party dependencies.
- Single call to ``setup_logging()`` at application startup configures the
  root logger; subsequent ``get_logger(__name__)`` calls are cheap.
- In production (JSON mode), log records are structured for ingestion by
  log aggregators (e.g., Cloud Logging, Datadog).
- Colour codes are disabled automatically when stdout is not a TTY
  (e.g., when piped or running in CI).
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_LEVEL: int = logging.INFO
_DEFAULT_LOG_DIR: str = "logs"
_DEFAULT_FILENAME: str = "signmotionai.log"
_MAX_BYTES: int = 10 * 1024 * 1024  # 10 MB
_BACKUP_COUNT: int = 5

_SETUP_DONE: bool = False  # Guard against double-initialization


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------


class _ConsoleFormatter(logging.Formatter):
    """
    Human-readable, colour-coded formatter for console (TTY) output.

    Colours are suppressed when stdout is not a terminal, ensuring clean
    output in CI pipelines and log redirection scenarios.
    """

    _ANSI: Dict[str, str] = {
        "DEBUG":    "\033[36m",    # Cyan
        "INFO":     "\033[32m",    # Green
        "WARNING":  "\033[33m",    # Yellow
        "ERROR":    "\033[31m",    # Red
        "CRITICAL": "\033[35;1m",  # Bold Magenta
        "RESET":    "\033[0m",
    }

    _USE_COLOUR: bool = sys.stdout.isatty() if hasattr(sys.stdout, "isatty") else False

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        if self._USE_COLOUR:
            colour = self._ANSI.get(record.levelname, "")
            reset = self._ANSI["RESET"]
            level_tag = f"{colour}[{record.levelname:<8}]{reset}"
        else:
            level_tag = f"[{record.levelname:<8}]"

        # Optional context annotations
        context_parts: list[str] = []
        if hasattr(record, "experiment"):
            context_parts.append(f"exp={record.experiment}")
        if hasattr(record, "phase"):
            context_parts.append(f"phase={record.phase}")
        if hasattr(record, "step"):
            context_parts.append(f"step={record.step}")
        context = f" ({', '.join(context_parts)})" if context_parts else ""

        base = f"{timestamp} {level_tag} {record.name}{context}: {record.getMessage()}"

        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)

        return base


class _JsonFormatter(logging.Formatter):
    """
    Structured JSON formatter for production / log-aggregator ingestion.

    Each log record is emitted as a single-line JSON object, making it
    trivial to parse and filter with tools like ``jq`` or Cloud Logging.
    """

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Optional context fields
        for field in ("experiment", "phase", "step", "epoch"):
            if hasattr(record, field):
                payload[field] = getattr(record, field)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Context Injection
# ---------------------------------------------------------------------------


class _ContextFilter(logging.Filter):
    """
    Injects contextual key-value pairs into every log record.

    This allows callers to attach experiment metadata once (e.g., at the
    start of a training run) rather than repeating it in every log call.

    Example
    -------
    >>> logger = get_logger(__name__)
    >>> ctx = LogContext(experiment="run_001", phase="training", step=42)
    >>> ctx.bind(logger)
    >>> logger.info("Batch processed.")
    # → includes experiment=run_001, phase=training, step=42 in the record
    """

    def __init__(self, **context: Any) -> None:
        super().__init__()
        self._context = context

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        for key, value in self._context.items():
            setattr(record, key, value)
        return True

    def update(self, **kwargs: Any) -> None:
        """Update specific context fields without replacing the entire context."""
        self._context.update(kwargs)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[str] = None,
    log_filename: str = _DEFAULT_FILENAME,
    json_format: bool = False,
    console: bool = True,
    max_bytes: int = _MAX_BYTES,
    backup_count: int = _BACKUP_COUNT,
) -> None:
    """
    Configure the root logger for the entire application.

    Must be called **once** at application startup (e.g., in ``main()`` or
    the FastAPI ``lifespan`` handler). Subsequent calls are no-ops.

    Parameters
    ----------
    level : str
        Minimum log level. One of DEBUG, INFO, WARNING, ERROR, CRITICAL.
    log_dir : Optional[str]
        Directory for log files. If None, file logging is disabled.
    log_filename : str
        Name of the log file (inside log_dir).
    json_format : bool
        If True, use structured JSON output instead of human-readable text.
    console : bool
        If True, attach a StreamHandler to stdout.
    max_bytes : int
        Maximum bytes per log file before rotation.
    backup_count : int
        Number of rotated log files to keep.
    """
    global _SETUP_DONE
    if _SETUP_DONE:
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric_level)

    formatter: logging.Formatter = (
        _JsonFormatter() if json_format else _ConsoleFormatter()
    )

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        # Console always uses human-readable format, even in json_format mode
        console_handler.setFormatter(
            _ConsoleFormatter() if json_format else formatter
        )
        root.addHandler(console_handler)

    # Rotating file handler
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_path = log_path / log_filename

        file_handler = logging.handlers.RotatingFileHandler(
            filename=file_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        # Files always use JSON format for easy post-hoc analysis
        file_handler.setFormatter(formatter if json_format else _JsonFormatter())
        root.addHandler(file_handler)

    # Silence overly verbose third-party loggers
    for noisy_logger in ("transformers", "datasets", "urllib3", "PIL"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    _SETUP_DONE = True
    root.info(
        "Logging initialised.",
        extra={"level": level, "log_dir": str(log_dir) if log_dir else "disabled"},
    )


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger.

    Parameters
    ----------
    name : str
        Logger name — conventionally ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger

    Example
    -------
    >>> logger = get_logger(__name__)
    >>> logger.info("Module initialised.")
    """
    return logging.getLogger(name)


def reset_logging() -> None:
    """
    Reset the logging configuration.

    Intended for use in tests only — allows ``setup_logging`` to be called
    again from a clean state.
    """
    global _SETUP_DONE
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()
    _SETUP_DONE = False
