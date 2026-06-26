"""
tests/conftest.py
-----------------
Shared pytest fixtures for the entire SignMotionAI test suite.

Fixtures defined here are available to ALL test modules without explicit imports.

Fixture design principles
--------------------------
- Prefer small, focused fixtures over large monolithic ones.
- Use ``tmp_path`` (pytest built-in) for file-system isolation.
- Mark fixtures that are slow or require I/O with ``scope="session"``
  to avoid repeated setup.
- Never depend on production data files in unit tests — use factories.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Dict, Any, Generator

import pytest
import yaml

# ---------------------------------------------------------------------------
# Path Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path to the project root directory (signmotionai/)."""
    # conftest.py lives at tests/conftest.py → parent.parent = project root
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def configs_dir(project_root: Path) -> Path:
    """Absolute path to the configs/ directory."""
    return project_root / "configs"


@pytest.fixture(scope="session")
def base_config_path(configs_dir: Path) -> Path:
    """Absolute path to configs/base.yaml."""
    return configs_dir / "base.yaml"


# ---------------------------------------------------------------------------
# Configuration Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_config_dict() -> Dict[str, Any]:
    """
    A minimal but fully valid configuration dictionary.

    Used in unit tests that need a config object but don't care about
    specific hyperparameter values.
    """
    return {
        "project": {
            "name": "test-project",
            "version": "0.0.1",
            "seed": 0,
            "device": "cpu",
        },
        "data": {
            "raw_dir": "data/raw",
            "processed_dir": "data/processed",
            "splits_dir": "data/splits",
            "cache_dir": "data/cache",
            "train_split": 0.85,
            "val_split": 0.10,
            "test_split": 0.05,
            "max_sentence_length": 64,
            "max_token_length": 128,
            "num_workers": 0,  # 0 = main process (avoids multiprocessing in tests)
            "pin_memory": False,
        },
        "model": {},       # Uses all Pydantic defaults
        "training": {},    # Uses all Pydantic defaults
        "inference": {},   # Uses all Pydantic defaults
        "logging": {
            "level": "DEBUG",
            "console": False,   # Suppress console output in tests
        },
        "paths": {},       # Uses all Pydantic defaults
    }


@pytest.fixture
def tmp_config_yaml(tmp_path: Path, minimal_config_dict: Dict[str, Any]) -> Path:
    """
    Write ``minimal_config_dict`` to a temporary YAML file and return its path.

    Useful for testing ``ConfigLoader.load()`` with a file path.
    """
    config_file = tmp_path / "test_config.yaml"
    with open(config_file, "w", encoding="utf-8") as f:
        yaml.dump(minimal_config_dict, f, default_flow_style=False)
    return config_file


# ---------------------------------------------------------------------------
# Dataset Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_motion_tokens() -> Dict[str, Any]:
    """
    A minimal, well-formed motion token sample as it would appear in the CSV.

    The token sequences are intentionally short (5 tokens) for test speed.
    """
    return {
        "sentence": "Hello, how are you?",
        "gloss": "HELLO HOW ARE YOU",
        "base_tokens": [10, 20, 30, 40, 50],
        "residual_1": [11, 21, 31, 41, 51],
        "residual_2": [12, 22, 32, 42, 52],
        "residual_3": [13, 23, 33, 43, 53],
        "residual_4": [14, 24, 34, 44, 54],
        "residual_5": [15, 25, 35, 45, 55],
    }


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Temporary directory structure mirroring the real data/ directory."""
    for subdir in ("raw", "processed", "splits", "cache"):
        (tmp_path / subdir).mkdir(parents=True)
    return tmp_path


# ---------------------------------------------------------------------------
# Logging Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_logging_state() -> Generator[None, None, None]:
    """
    Reset logging configuration before each test.

    Marked ``autouse=True`` to run automatically for every test function,
    preventing state leakage between tests that call ``setup_logging()``.
    """
    from src.utils import logging as sml_logging
    sml_logging.reset_logging()
    yield
    sml_logging.reset_logging()
