"""
signmotionai.utils
==================
Shared utilities for SignMotionAI.

Modules
-------
config.py     — ConfigLoader: YAML loading, env-var substitution, Pydantic validation
logging.py    — Structured logging setup: console (coloured) + rotating JSON file
"""

from src.utils.config import ConfigLoader, SignMotionConfig
from src.utils.logging import get_logger, setup_logging

__all__ = [
    "ConfigLoader",
    "SignMotionConfig",
    "get_logger",
    "setup_logging",
]
