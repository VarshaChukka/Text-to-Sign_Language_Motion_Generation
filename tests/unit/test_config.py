"""
tests/unit/test_config.py
--------------------------
Unit tests for src/utils/config.py.

Tests cover:
  - ConfigLoader.load() with the real configs/base.yaml
  - ConfigLoader.from_dict() with minimal dicts
  - Pydantic validation (correct types, invalid values)
  - Environment variable substitution
  - Deep merge behaviour
  - Error handling (missing file, missing required env var)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import pytest

from src.utils.config import (
    ConfigLoader,
    SignMotionConfig,
    _deep_merge,
    _substitute_env_vars,
)


# ===========================================================================
# _substitute_env_vars — unit tests
# ===========================================================================


class TestSubstituteEnvVars:
    """Unit tests for the internal env-var substitutor."""

    def test_substitutes_set_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_DIR", "/custom/path")
        result = _substitute_env_vars("${MY_DIR:-/default/path}")
        assert result == "/custom/path"

    def test_uses_default_when_var_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("MY_DIR", raising=False)
        result = _substitute_env_vars("${MY_DIR:-/default/path}")
        assert result == "/default/path"

    def test_empty_string_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPTIONAL_VAR", raising=False)
        result = _substitute_env_vars("${OPTIONAL_VAR:-}")
        assert result == ""

    def test_required_variable_raises_when_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("REQUIRED_VAR", raising=False)
        with pytest.raises(KeyError, match="REQUIRED_VAR"):
            _substitute_env_vars("${REQUIRED_VAR}")

    def test_nested_dict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        obj = {"logging": {"level": "${LOG_LEVEL:-INFO}"}}
        result = _substitute_env_vars(obj)
        assert result["logging"]["level"] == "DEBUG"

    def test_list_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ITEM_A", "hello")
        obj = ["${ITEM_A:-default}", "static"]
        result = _substitute_env_vars(obj)
        assert result == ["hello", "static"]

    def test_non_string_scalars_pass_through(self) -> None:
        """Integers, floats, booleans, and None should not be altered."""
        assert _substitute_env_vars(42) == 42
        assert _substitute_env_vars(3.14) == 3.14
        assert _substitute_env_vars(True) is True
        assert _substitute_env_vars(None) is None

    def test_string_without_substitution_unchanged(self) -> None:
        assert _substitute_env_vars("plain string") == "plain string"


# ===========================================================================
# _deep_merge — unit tests
# ===========================================================================


class TestDeepMerge:
    """Unit tests for the deep merge utility."""

    def test_non_overlapping_keys_combined(self) -> None:
        result = _deep_merge({"a": 1}, {"b": 2})
        assert result == {"a": 1, "b": 2}

    def test_override_value_wins(self) -> None:
        result = _deep_merge({"a": 1}, {"a": 99})
        assert result == {"a": 99}

    def test_nested_dicts_merged_recursively(self) -> None:
        base = {"model": {"d_model": 512, "nhead": 8}}
        override = {"model": {"d_model": 256}}
        result = _deep_merge(base, override)
        assert result == {"model": {"d_model": 256, "nhead": 8}}

    def test_list_override_not_merged(self) -> None:
        """Lists are replaced, not extended."""
        base = {"tags": ["a", "b"]}
        override = {"tags": ["c"]}
        result = _deep_merge(base, override)
        assert result["tags"] == ["c"]

    def test_base_not_mutated(self) -> None:
        base = {"a": {"b": 1}}
        override = {"a": {"b": 2}}
        _deep_merge(base, override)
        assert base == {"a": {"b": 1}}  # base unchanged


# ===========================================================================
# ConfigLoader.from_dict — unit tests
# ===========================================================================


class TestConfigLoaderFromDict:
    """Tests for the dictionary-based constructor path."""

    def test_returns_sign_motion_config(
        self, minimal_config_dict: Dict[str, Any]
    ) -> None:
        config = ConfigLoader.from_dict(minimal_config_dict)
        assert isinstance(config, SignMotionConfig)

    def test_project_fields_loaded(
        self, minimal_config_dict: Dict[str, Any]
    ) -> None:
        config = ConfigLoader.from_dict(minimal_config_dict)
        assert config.project.name == "test-project"
        assert config.project.seed == 0
        assert config.project.device == "cpu"

    def test_model_defaults_populated(
        self, minimal_config_dict: Dict[str, Any]
    ) -> None:
        config = ConfigLoader.from_dict(minimal_config_dict)
        assert config.model.generator.d_model == 512
        assert config.model.generator.nhead == 8
        assert config.model.motion_codec.token_vocab_size == 512
        assert config.model.motion_codec.num_rvq_layers == 6

    def test_invalid_device_raises(
        self, minimal_config_dict: Dict[str, Any]
    ) -> None:
        minimal_config_dict["project"]["device"] = "tpu"
        with pytest.raises(Exception):  # pydantic.ValidationError
            ConfigLoader.from_dict(minimal_config_dict)

    def test_split_sum_not_one_raises(
        self, minimal_config_dict: Dict[str, Any]
    ) -> None:
        minimal_config_dict["data"]["train_split"] = 0.8
        minimal_config_dict["data"]["val_split"] = 0.1
        minimal_config_dict["data"]["test_split"] = 0.2  # sum = 1.1
        with pytest.raises(Exception):
            ConfigLoader.from_dict(minimal_config_dict)

    def test_head_dim_divisibility_raises(
        self, minimal_config_dict: Dict[str, Any]
    ) -> None:
        """d_model must be divisible by nhead."""
        minimal_config_dict["model"] = {
            "generator": {"d_model": 512, "nhead": 7}  # 512 % 7 != 0
        }
        with pytest.raises(Exception):
            ConfigLoader.from_dict(minimal_config_dict)


# ===========================================================================
# ConfigLoader.load — file-based integration tests
# ===========================================================================


@pytest.mark.integration
class TestConfigLoaderLoad:
    """Tests that load the real base.yaml from disk."""

    def test_loads_base_config_successfully(self, base_config_path: Path) -> None:
        config = ConfigLoader.load(config_path=base_config_path)
        assert isinstance(config, SignMotionConfig)

    def test_project_name_is_signmotionai(self, base_config_path: Path) -> None:
        config = ConfigLoader.load(config_path=base_config_path)
        assert config.project.name == "SignMotionAI"

    def test_constants_match_dataset(self, base_config_path: Path) -> None:
        """Token vocab and RVQ layers must match Motion-S dataset constants."""
        config = ConfigLoader.load(config_path=base_config_path)
        assert config.model.motion_codec.token_vocab_size == 512
        assert config.model.motion_codec.num_rvq_layers == 6

    def test_env_override_data_dir(
        self, base_config_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Environment variables must override YAML default values."""
        monkeypatch.setenv("DATA_DIR", "/colab/drive/MyDrive/data")
        config = ConfigLoader.load(config_path=base_config_path)
        assert config.paths.data_dir == "/colab/drive/MyDrive/data"

    def test_runtime_overrides_applied(self, base_config_path: Path) -> None:
        config = ConfigLoader.load(
            config_path=base_config_path,
            overrides={"training": {"learning_rate": 5e-5, "batch_size": 64}},
        )
        assert config.training.learning_rate == pytest.approx(5e-5)
        assert config.training.batch_size == 64

    def test_missing_config_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            ConfigLoader.load(config_path="/nonexistent/path/config.yaml")

    def test_config_repr_is_informative(self, base_config_path: Path) -> None:
        config = ConfigLoader.load(config_path=base_config_path)
        r = repr(config)
        assert "SignMotionConfig" in r
        assert "SignMotionAI" in r

    def test_load_from_tmp_yaml(self, tmp_config_yaml: Path) -> None:
        """ConfigLoader.load() works with any valid YAML file path."""
        config = ConfigLoader.load(config_path=tmp_config_yaml)
        assert isinstance(config, SignMotionConfig)
        assert config.project.name == "test-project"


# ===========================================================================
# SignMotionConfig — property tests
# ===========================================================================


class TestSignMotionConfigProperties:
    """Test derived properties on sub-config models."""

    def test_data_raw_dir_path_is_path_object(
        self, minimal_config_dict: Dict[str, Any]
    ) -> None:
        config = ConfigLoader.from_dict(minimal_config_dict)
        assert isinstance(config.data.raw_dir_path, Path)

    def test_paths_checkpoint_dir_path(
        self, minimal_config_dict: Dict[str, Any]
    ) -> None:
        config = ConfigLoader.from_dict(minimal_config_dict)
        assert isinstance(config.paths.checkpoint_dir_path, Path)
