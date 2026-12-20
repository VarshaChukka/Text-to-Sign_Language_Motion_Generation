"""
signmotionai.utils.config
==========================
Configuration loading, validation, and merging for SignMotionAI.

The ``ConfigLoader`` class is the single entry point for loading project
configuration. It:

  1. Reads one or more YAML files from ``configs/``.
  2. Resolves ``${ENV_VAR:-default}`` substitutions using the current environment
     (and values from a ``.env`` file if python-dotenv is available).
  3. Deep-merges additional config dicts or override YAML files on top of the base.
  4. Validates the merged result using Pydantic models.
  5. Returns a typed, immutable ``SignMotionConfig`` object.

This design means:
  - All config access is type-safe (mypy / IDE autocomplete works).
  - Local dev, Colab, and Docker environments differ only in env vars / .env files.
  - No source code changes are required when switching environments.

Usage
-----
Basic (load defaults)::

    from src.utils.config import ConfigLoader
    config = ConfigLoader.load()
    print(config.project.name)          # "SignMotionAI"
    print(config.model.generator.d_model)  # 512

With environment overrides (Colab)::

    # In Colab cell, set before loading:
    import os
    os.environ["DATA_RAW_DIR"] = "/content/drive/MyDrive/signmotionai/data/raw"
    config = ConfigLoader.load()
    print(config.data.raw_dir)          # /content/drive/MyDrive/...

With runtime overrides (e.g., hyperparameter sweep)::

    config = ConfigLoader.load(
        overrides={"training": {"learning_rate": 5e-5, "batch_size": 64}}
    )
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env file if present (fail silently if python-dotenv not installed)
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)  # os.environ values take precedence over .env
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Environment Variable Substitutor
# ---------------------------------------------------------------------------

_ENV_VAR_RE = re.compile(r"\$\{([^}:]+)(?::-(.*?))?\}")
"""
Matches shell-style variable references with optional defaults:
  ${VAR_NAME}           — required variable, raises if missing
  ${VAR_NAME:-default}  — optional variable, uses default if missing
"""


def _substitute_env_vars(obj: Any) -> Any:
    """
    Recursively walk a parsed YAML structure and substitute all
    ``${VAR:-default}`` patterns with their environment values.

    Parameters
    ----------
    obj : Any
        A dict, list, or scalar value from ``yaml.safe_load``.

    Returns
    -------
    Any
        The same structure with all env-var patterns resolved.

    Raises
    ------
    KeyError
        If a required variable (no default specified) is not set.
    """
    if isinstance(obj, str):
        def _replace(m: re.Match) -> str:
            var_name = m.group(1)
            default = m.group(2)   # None if no :- was present
            if var_name in os.environ:
                return os.environ[var_name]
            if default is not None:
                return default
            raise KeyError(
                f"Required environment variable '{var_name}' is not set and "
                f"no default was provided in the config. "
                f"Set it in your .env file or environment."
            )
        return _ENV_VAR_RE.sub(_replace, obj)

    if isinstance(obj, dict):
        return {k: _substitute_env_vars(v) for k, v in obj.items()}

    if isinstance(obj, list):
        return [_substitute_env_vars(item) for item in obj]

    return obj   # int, float, bool, None — pass through unchanged


# ---------------------------------------------------------------------------
# Deep Merge Helper
# ---------------------------------------------------------------------------


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge ``override`` into ``base``, returning a new dict.

    Rules:
      - If both values are dicts, merge them recursively.
      - Otherwise, the override value wins.
      - Keys in ``base`` not present in ``override`` are preserved.

    Parameters
    ----------
    base : Dict[str, Any]
    override : Dict[str, Any]

    Returns
    -------
    Dict[str, Any]
        Merged dictionary.
    """
    result = dict(base)
    for key, override_value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(override_value, dict):
            result[key] = _deep_merge(result[key], override_value)
        else:
            result[key] = override_value
    return result


# ---------------------------------------------------------------------------
# Pydantic Configuration Models
# ---------------------------------------------------------------------------


class StrictBaseModel(BaseModel):
    """
    Base class for all SignMotionAI config models.

    Sets ``extra="forbid"`` so that unrecognized keys in a YAML file or
    override dict raise a validation error immediately, instead of being
    silently discarded. This prevents configuration drift where a value
    is edited in YAML but has no effect because the schema doesn't define
    that field (or the field was moved/renamed and the YAML wasn't updated).
    """

    model_config = {"extra": "forbid"}


class ProjectConfig(StrictBaseModel):
    """Top-level project metadata."""

    name: str = "SignMotionAI"
    version: str = "0.1.0"
    description: str = ""
    seed: int = 42
    device: str = "auto"

    @field_validator("device")
    @classmethod
    def _validate_device(cls, v: str) -> str:
        valid = {"auto", "cpu", "cuda", "mps"}
        if v not in valid:
            raise ValueError(f"device must be one of {valid}. Got '{v}'.")
        return v


class DataConfig(StrictBaseModel):
    """Data pipeline configuration."""

    data_dir: str = "data"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    splits_dir: str = "data/splits"
    cache_dir: str = "data/cache"
    train_filename: str = "train.csv"
    test_filename: str = "test.csv"
    train_split: float = 0.85
    val_split: float = 0.10
    test_split: float = 0.05
    max_sentence_length: int = 128
    max_token_length: int = 512
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

    # ---- Raw dataset layout (Phase 3) --------------------------------
    bvh_subdir: str = "Train_bvh"
    """Subdirectory of ``raw_dir`` containing per-sample .bvh motion capture files."""

    motion_features_subdir: str = "Motion-Features"
    """Subdirectory of ``raw_dir`` containing per-sample .npy SMPL-X feature files."""

    # ---- Processed dataset output (Phase 3) ---------------------------
    processed_train_filename: str = "train_processed.jsonl"
    """Filename (inside ``processed_dir``) for the preprocessed training records."""

    processed_test_filename: str = "test_processed.jsonl"
    """Filename (inside ``processed_dir``) for the preprocessed test records."""

    processed_metadata_filename: str = "preprocessing_metadata.json"
    """Filename (inside ``processed_dir``) for the preprocessing run summary/metadata."""

    @model_validator(mode="after")
    def _validate_splits(self) -> "DataConfig":
        total = round(self.train_split + self.val_split + self.test_split, 6)
        if abs(total - 1.0) > 1e-5:
            raise ValueError(
                f"train_split + val_split + test_split must equal 1.0. Got {total}."
            )
        return self

    @property
    def raw_dir_path(self) -> Path:
        return Path(self.raw_dir)

    @property
    def processed_dir_path(self) -> Path:
        return Path(self.processed_dir)

    @property
    def bvh_dir_path(self) -> Path:
        """Resolved path to the raw .bvh directory: ``{raw_dir}/{bvh_subdir}``."""
        return self.raw_dir_path / self.bvh_subdir

    @property
    def motion_features_dir_path(self) -> Path:
        """Resolved path to the raw .npy directory: ``{raw_dir}/{motion_features_subdir}``."""
        return self.raw_dir_path / self.motion_features_subdir

    @property
    def train_csv_path(self) -> Path:
        """Resolved path to the raw training CSV."""
        return self.raw_dir_path / self.train_filename

    @property
    def test_csv_path(self) -> Path:
        """Resolved path to the raw test CSV."""
        return self.raw_dir_path / self.test_filename

    @property
    def processed_train_path(self) -> Path:
        """Resolved path to the processed training JSONL output."""
        return self.processed_dir_path / self.processed_train_filename

    @property
    def processed_test_path(self) -> Path:
        """Resolved path to the processed test JSONL output."""
        return self.processed_dir_path / self.processed_test_filename

    @property
    def processed_metadata_path(self) -> Path:
        """Resolved path to the preprocessing metadata JSON output."""
        return self.processed_dir_path / self.processed_metadata_filename


class TextEncoderConfig(StrictBaseModel):
    """Pre-trained text encoder settings."""

    name: str = "google/flan-t5-base"
    freeze: bool = True
    output_dim: int = 768


class GeneratorConfig(StrictBaseModel):
    """Text-to-token Transformer generator architecture."""

    d_model: int = 512
    nhead: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    dim_feedforward: int = 2048
    dropout: float = 0.1
    max_seq_length: int = 512
    activation: str = "gelu"
    layer_norm_eps: float = 1e-5
    token_vocab_size: int = 512
    num_rvq_layers: int = 6
    share_token_embeddings: bool = False
    positional_encoding: str = "sinusoidal"

    @field_validator("nhead")
    @classmethod
    def _heads_divisible(cls, v: int, info: Any) -> int:
        # Will be validated properly once d_model is available via model_validator
        return v

    @model_validator(mode="after")
    def _validate_head_dim(self) -> "GeneratorConfig":
        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})."
            )
        return self


class ReconstructionConfig(StrictBaseModel):
    enabled: bool = False
    decoder_type: str = "mlp"


class MotionCodecConfig(StrictBaseModel):
    """RVQ motion codec parameters (read from dataset)."""

    token_vocab_size: int = 512
    num_rvq_layers: int = 6
    code_dim: int = 512
    layer_names: List[str] = Field(
        default=[
            "base_tokens", "residual_1", "residual_2",
            "residual_3", "residual_4", "residual_5",
        ]
    )
    # Special token IDs — all must be outside the genuine motion-code range [0, 511].
    # Layout:  512 = PAD  |  513 = BOS  |  514 = EOS  (see src/constants.py).
    pad_token_id: int = 512
    bos_token_id: int = 513
    eos_token_id: int = 514
    motion_feature_dim: int = 668
    reconstruction: ReconstructionConfig = Field(default_factory=ReconstructionConfig)

    @model_validator(mode="after")
    def _validate_special_tokens(self) -> "MotionCodecConfig":
        """
        Ensure PAD, BOS, and EOS are distinct and outside the genuine
        motion-code range [0, token_vocab_size - 1].

        The full codebook occupies IDs [0, token_vocab_size - 1] (default
        [0, 511]).  Any special token that falls inside this range would
        silently alias a real motion code, corrupting loss masking, embedding
        tables (padding_idx), or teacher-forcing inputs.
        """
        codebook_max = self.token_vocab_size - 1
        specials = {
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
        }
        for name, value in specials.items():
            if 0 <= value <= codebook_max:
                raise ValueError(
                    f"{name} ({value}) overlaps the RVQ codebook [0, {codebook_max}]. "
                    f"Special tokens must be outside the genuine motion-code range. "
                    f"Use values > {codebook_max} (e.g. PAD=512, BOS=513, EOS=514)."
                )
        # All three must be distinct
        ids = list(specials.values())
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"pad_token_id, bos_token_id, and eos_token_id must all be distinct. "
                f"Got: pad={self.pad_token_id}, bos={self.bos_token_id}, eos={self.eos_token_id}."
            )
        return self


class TransformerDecoderConfig(StrictBaseModel):
    d_model: int = 512
    nhead: int = 8
    num_layers: int = 4
    dim_feedforward: int = 2048
    dropout: float = 0.1


class MLPDecoderConfig(StrictBaseModel):
    hidden_dims: List[int] = Field(default=[1024, 1024, 1024])
    dropout: float = 0.1
    activation: str = "gelu"
    use_layer_norm: bool = True


class MotionDecoderConfig(StrictBaseModel):
    """SMPL-X motion reconstruction decoder."""

    input_dim: int = 512
    output_dim: int = 668
    architecture: str = "mlp"
    mlp: MLPDecoderConfig = Field(default_factory=MLPDecoderConfig)
    transformer: TransformerDecoderConfig = Field(default_factory=TransformerDecoderConfig)
    normalize_output: bool = False
    clamp_output: bool = True
    output_activation: Optional[str] = None


class ModelConfig(StrictBaseModel):
    """Container for all model sub-configurations."""

    text_encoder: TextEncoderConfig = Field(default_factory=TextEncoderConfig)
    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)
    motion_codec: MotionCodecConfig = Field(default_factory=MotionCodecConfig)
    motion_decoder: MotionDecoderConfig = Field(default_factory=MotionDecoderConfig)


class TrainingConfig(StrictBaseModel):
    """Training loop hyperparameters."""

    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-6
    batch_size: int = 32
    num_epochs: int = 100
    warmup_steps: int = 4000
    gradient_clip_norm: float = 1.0
    weight_decay: float = 1e-5
    label_smoothing: float = 0.1
    accumulate_grad_batches: int = 1
    save_every_n_epochs: int = 5
    keep_last_n_checkpoints: int = 3
    eval_every_n_steps: int = 500
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 1e-4


class InferenceConfig(StrictBaseModel):
    """Inference-time generation settings."""

    checkpoint_path: Optional[str] = None
    max_generation_length: int = 512
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.9
    repetition_penalty: float = 1.0


class TensorBoardConfig(StrictBaseModel):
    enabled: bool = True
    log_dir: str = "logs/tensorboard"
    flush_secs: int = 30


class WandbConfig(StrictBaseModel):
    enabled: bool = False
    project: str = "signmotionai"
    entity: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


class LoggingConfig(StrictBaseModel):
    """Logging and monitoring configuration."""

    level: str = "INFO"
    log_dir: str = "logs"
    log_filename: str = "signmotionai.log"
    max_bytes: int = 10 * 1024 * 1024   # 10 MB
    backup_count: int = 5
    json_format: bool = False
    console: bool = True
    tensorboard: TensorBoardConfig = Field(default_factory=TensorBoardConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)


class PathsConfig(StrictBaseModel):
    """Consolidated output path configuration."""

    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
    output_dir: str = "outputs"
    log_dir: str = "logs"

    @property
    def checkpoint_dir_path(self) -> Path:
        return Path(self.checkpoint_dir)

    @property
    def output_dir_path(self) -> Path:
        return Path(self.output_dir)


class SignMotionConfig(StrictBaseModel):
    """
    Root configuration object for SignMotionAI.

    This is the single object passed throughout the application.
    All sub-configurations are accessible as typed attributes.
    """

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    model_config = {"extra": "forbid", "arbitrary_types_allowed": True}

    def __repr__(self) -> str:
        return (
            f"SignMotionConfig("
            f"project={self.project.name} v{self.project.version}, "
            f"device={self.project.device}, "
            f"d_model={self.model.generator.d_model}, "
            f"batch_size={self.training.batch_size}"
            f")"
        )


# ---------------------------------------------------------------------------
# ConfigLoader
# ---------------------------------------------------------------------------


class ConfigLoader:
    """
    Factory class for loading and validating ``SignMotionConfig`` objects.

    All classmethods are stateless — there is no instance to manage.
    Call ``ConfigLoader.load()`` to get a validated config.
    """

    # Default config file path (relative to project root)
    _DEFAULT_CONFIG: str = "configs/base.yaml"

    @classmethod
    def load(
        cls,
        config_path: Union[str, Path, None] = None,
        extra_configs: Optional[List[Union[str, Path]]] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> SignMotionConfig:
        """
        Load configuration from YAML, resolve env vars, merge overrides,
        and return a validated ``SignMotionConfig``.

        Parameters
        ----------
        config_path : Union[str, Path, None]
            Path to the primary YAML config file.
            Defaults to ``configs/base.yaml`` relative to the current directory,
            or the ``SIGNMOTIONAI_CONFIG`` environment variable if set.
        extra_configs : Optional[List[Union[str, Path]]]
            Additional YAML files to deep-merge on top of the base config.
            Useful for model-specific overrides (e.g., ``configs/model/generator.yaml``).
        overrides : Optional[Dict[str, Any]]
            Python dict to deep-merge last — highest precedence.
            Useful for programmatic overrides (e.g., hyperparameter sweeps).

        Returns
        -------
        SignMotionConfig
            Fully validated configuration object.

        Raises
        ------
        FileNotFoundError
            If the specified config file does not exist.
        pydantic.ValidationError
            If the merged config fails schema validation.
        KeyError
            If a required environment variable is missing.
        """
        # Resolve config path
        resolved_path = cls._resolve_path(config_path)

        # Load and substitute base config
        raw = cls._load_yaml(resolved_path)

        # Merge extra configs
        if extra_configs:
            for extra_path in extra_configs:
                extra_raw = cls._load_yaml(Path(extra_path))
                raw = _deep_merge(raw, extra_raw)

        # Apply runtime overrides (highest precedence)
        if overrides:
            raw = _deep_merge(raw, overrides)

        # Validate and return
        return SignMotionConfig(**raw)

    @classmethod
    def _resolve_path(cls, config_path: Union[str, Path, None]) -> Path:
        """Resolve the config path, checking env var and default fallbacks."""
        if config_path is not None:
            path = Path(config_path)
        else:
            env_path = os.environ.get("SIGNMOTIONAI_CONFIG")
            path = Path(env_path) if env_path else Path(cls._DEFAULT_CONFIG)

        if not path.exists():
            raise FileNotFoundError(
                f"Config file not found: {path.resolve()}\n"
                f"Ensure you are running from the project root directory, "
                f"or set SIGNMOTIONAI_CONFIG to the correct path."
            )
        return path

    @classmethod
    def _load_yaml(cls, path: Path) -> Dict[str, Any]:
        """Load a YAML file and resolve environment variable substitutions."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        if not isinstance(raw, dict):
            raise ValueError(
                f"Config file must contain a YAML mapping (dict) at the top level. "
                f"Got {type(raw).__name__} in {path}."
            )

        return _substitute_env_vars(raw)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SignMotionConfig:
        """
        Build a ``SignMotionConfig`` directly from a Python dictionary.

        Useful in tests and Jupyter notebooks where YAML files may not
        be available.

        Parameters
        ----------
        data : Dict[str, Any]
            Configuration dictionary (same structure as the YAML files).
        """
        return SignMotionConfig(**data)