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


@pytest.fixture
def synthetic_raw_dataset(tmp_path: Path) -> Dict[str, Any]:
    """
    Build a small, deterministic synthetic raw dataset on disk, mirroring
    the real Motion-S layout (``train.csv``, ``test.csv``,
    ``Motion-Features/*.npy``).

    Used by Phase 3 data-pipeline tests instead of the real dataset (which
    is not present in this environment — see project_report.md). Every
    row's outcome is deliberately deterministic and documented via the
    returned dict so tests can assert on exact keep/drop behavior.

    Returns
    -------
    Dict[str, Any]
        Keys:
          - ``raw_dir`` (Path): root of the synthetic raw dataset.
          - ``kept_train_ids`` (List[str]): sample_ids expected to survive
            preprocessing.
          - ``missing_feature_ids`` (List[str]): sample_ids dropped because
            their ``.npy`` file is (deliberately) absent.
          - ``malformed_token_id`` (str): sample_id with an unparsable
            token column.
          - ``empty_sentence_id`` (str): sample_id with an empty sentence.
          - ``kept_test_ids`` (List[str]): sample_ids expected to survive
            in the token-less test split.
          - ``dropped_test_id`` (str): test-split sample_id with an empty
            sentence (expected to be dropped).
    """
    import numpy as np
    import pandas as pd

    raw_dir = tmp_path / "raw"
    features_dir = raw_dir / "Motion-Features"
    bvh_dir = raw_dir / "Train_bvh"
    features_dir.mkdir(parents=True)
    bvh_dir.mkdir(parents=True)

    kept_train_ids = [f"{1000 + i}" for i in range(4)]
    missing_feature_ids = [f"{1000 + i}" for i in (4, 5)]
    malformed_token_id = "2000"
    empty_sentence_id = "2001"

    rows = []
    for sid in kept_train_ids + missing_feature_ids:
        seq_len = 3
        rows.append(
            {
                "id": sid,
                "sentence": f"Sentence for sample {sid}",
                "gloss": f"GLOSS {sid} //",
                "base_tokens": "[1, 2, 3]",
                "residual_1": "[1, 2, 3]",
                "residual_2": "[1, 2, 3]",
                "residual_3": "[1, 2, 3]",
                "residual_4": "[1, 2, 3]",
                "residual_5": "[1, 2, 3]",
            }
        )
        if sid in kept_train_ids:
            np.save(features_dir / f"{sid}.npy", np.zeros((seq_len, 668), dtype="float32"))
            (bvh_dir / f"{sid}.bvh").write_text("HIERARCHY\n")
        # missing_feature_ids: deliberately no .npy written

    rows.append(
        {
            "id": malformed_token_id,
            "sentence": "Broken token row",
            "gloss": "BROKEN",
            "base_tokens": "not-a-list",
            "residual_1": "[1]",
            "residual_2": "[1]",
            "residual_3": "[1]",
            "residual_4": "[1]",
            "residual_5": "[1]",
        }
    )
    np.save(features_dir / f"{malformed_token_id}.npy", np.zeros((1, 668), dtype="float32"))

    rows.append(
        {
            "id": empty_sentence_id,
            "sentence": "",
            "gloss": "EMPTY",
            "base_tokens": "[1, 2]",
            "residual_1": "[1, 2]",
            "residual_2": "[1, 2]",
            "residual_3": "[1, 2]",
            "residual_4": "[1, 2]",
            "residual_5": "[1, 2]",
        }
    )
    np.save(features_dir / f"{empty_sentence_id}.npy", np.zeros((2, 668), dtype="float32"))

    pd.DataFrame(rows).to_csv(raw_dir / "train.csv", index=False)

    kept_test_ids = ["3000", "3001"]
    dropped_test_id = "3002"
    test_rows = [
        {"id": kept_test_ids[0], "sentence": "First test sentence", "gloss": "TEST ONE"},
        {"id": kept_test_ids[1], "sentence": "Second test sentence", "gloss": ""},
        {"id": dropped_test_id, "sentence": "", "gloss": "SHOULD DROP"},
    ]
    pd.DataFrame(test_rows).to_csv(raw_dir / "test.csv", index=False)

    return {
        "raw_dir": raw_dir,
        "kept_train_ids": kept_train_ids,
        "missing_feature_ids": missing_feature_ids,
        "malformed_token_id": malformed_token_id,
        "empty_sentence_id": empty_sentence_id,
        "kept_test_ids": kept_test_ids,
        "dropped_test_id": dropped_test_id,
    }


@pytest.fixture
def phase3_config(synthetic_raw_dataset: Dict[str, Any], tmp_path: Path):
    """
    A fully validated ``SignMotionConfig`` pointed at the
    ``synthetic_raw_dataset`` fixture's raw directory, with a
    ``processed_dir`` inside ``tmp_path`` (auto-cleaned by pytest).
    """
    from src.utils.config import ConfigLoader

    return ConfigLoader.load(
        overrides={
            "data": {
                "raw_dir": str(synthetic_raw_dataset["raw_dir"]),
                "processed_dir": str(tmp_path / "processed"),
                "num_workers": 0,
                "train_split": 0.75,
                "val_split": 0.25,
                "test_split": 0.0,
            },
            "training": {"batch_size": 2},
            "logging": {"console": False},
        }
    )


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