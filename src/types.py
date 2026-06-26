"""
signmotionai.types
==================
Shared type definitions for SignMotionAI.

All public dataclasses and TypedDicts used as interfaces between pipeline
modules are defined here. This module has **zero** dependencies on other
project modules and may be imported by any layer of the stack.

Design principles
-----------------
- Use ``dataclasses.dataclass`` with ``frozen=True`` for immutable value objects.
- Validate invariants in ``__post_init__`` to catch errors at construction time.
- Avoid placing business logic here; keep this module a pure data contract layer.
- Type annotations use the standard library only (no third-party types).
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional, Tuple

from src.constants import NUM_RVQ_LAYERS, TOKEN_VOCAB_SIZE


# ---------------------------------------------------------------------------
# Core Domain Types
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MotionSample:
    """
    A single sample from the Motion-S dataset.

    This is the canonical data structure passed between the data loading
    layer and the model training/inference layer.

    Attributes
    ----------
    sentence : str
        Natural language input sentence (English).
    gloss : str
        Sign language gloss sequence corresponding to the sentence.
    base_tokens : Tuple[int, ...]
        Coarsest RVQ motion token layer. Each token ∈ [0, 511].
    residual_tokens : Tuple[Tuple[int, ...], ...]
        Five residual RVQ layers providing progressive motion refinement.
        Shape: (5, sequence_length). Each token ∈ [0, 511].
    sample_id : Optional[str]
        Dataset row identifier for traceability (e.g., CSV index).
    """

    sentence: str
    gloss: str
    base_tokens: Tuple[int, ...]
    residual_tokens: Tuple[Tuple[int, ...], ...]
    sample_id: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate structural invariants at construction time."""
        num_residual_layers = NUM_RVQ_LAYERS - 1  # 5

        if not self.sentence.strip():
            raise ValueError("MotionSample.sentence must not be empty.")

        if len(self.residual_tokens) != num_residual_layers:
            raise ValueError(
                f"Expected {num_residual_layers} residual token layers, "
                f"got {len(self.residual_tokens)}."
            )

        seq_len = len(self.base_tokens)
        for i, layer in enumerate(self.residual_tokens):
            if len(layer) != seq_len:
                raise ValueError(
                    f"residual_tokens[{i}] has length {len(layer)}, "
                    f"expected {seq_len} (same as base_tokens)."
                )

        max_token = TOKEN_VOCAB_SIZE - 1
        all_tokens = list(self.base_tokens) + [t for layer in self.residual_tokens for t in layer]
        invalid = [t for t in all_tokens if not (0 <= t <= max_token)]
        if invalid:
            raise ValueError(
                f"Token values must be in [0, {max_token}]. "
                f"Found invalid values: {invalid[:5]}{'...' if len(invalid) > 5 else ''}"
            )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def sequence_length(self) -> int:
        """Number of motion frames represented by this sample's tokens."""
        return len(self.base_tokens)

    @property
    def all_token_layers(self) -> Tuple[Tuple[int, ...], ...]:
        """
        All 6 RVQ token layers in hierarchical order.

        Returns
        -------
        Tuple[Tuple[int, ...], ...]
            Shape: (6, sequence_length).
            Index 0 = base_tokens (coarsest), index 5 = residual_5 (finest).
        """
        return (self.base_tokens,) + self.residual_tokens

    @classmethod
    def from_lists(
        cls,
        sentence: str,
        gloss: str,
        base_tokens: List[int],
        residual_tokens: List[List[int]],
        sample_id: Optional[str] = None,
    ) -> "MotionSample":
        """
        Convenience constructor accepting mutable lists (e.g., from pandas).

        Parameters
        ----------
        sentence : str
        gloss : str
        base_tokens : List[int]
        residual_tokens : List[List[int]]
            Outer list has 5 elements (one per residual layer).
        sample_id : Optional[str]
        """
        return cls(
            sentence=sentence,
            gloss=gloss,
            base_tokens=tuple(base_tokens),
            residual_tokens=tuple(tuple(layer) for layer in residual_tokens),
            sample_id=sample_id,
        )


# ---------------------------------------------------------------------------
# Inference Types
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class InferenceRequest:
    """
    Input contract for the SignMotionAI inference pipeline.

    Used by both the FastAPI layer and direct Python callers to pass
    requests to the inference engine in a validated, structured form.

    Attributes
    ----------
    text : str
        Natural language sentence to animate.
    temperature : float
        Softmax temperature for token sampling. Higher = more diverse output.
        Must be in (0.0, 2.0].
    top_p : float
        Nucleus sampling cumulative probability threshold.
        1.0 = no filtering (full distribution), 0.0 not valid.
    max_length : Optional[int]
        Maximum token sequence length to generate.
        If None, the model's configured default is used.
    """

    text: str
    temperature: float = 1.0
    top_p: float = 0.9
    max_length: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("InferenceRequest.text must not be empty.")
        if not (0.0 < self.temperature <= 2.0):
            raise ValueError(
                f"temperature must be in (0.0, 2.0]. Got {self.temperature}."
            )
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(
                f"top_p must be in (0.0, 1.0]. Got {self.top_p}."
            )
        if self.max_length is not None and self.max_length <= 0:
            raise ValueError(
                f"max_length must be a positive integer. Got {self.max_length}."
            )


@dataclasses.dataclass
class InferenceResult:
    """
    Output contract of the SignMotionAI inference pipeline.

    Attributes
    ----------
    text : str
        The original input sentence.
    generated_tokens : Tuple[Tuple[int, ...], ...]
        Generated RVQ token sequences.
        Shape: (6, sequence_length). Layer 0 = base, layers 1-5 = residuals.
    motion_features : Optional[List[List[float]]]
        Reconstructed SMPL-X motion feature vectors.
        Shape: (T, 668). None if motion reconstruction was not performed.
    generation_time_ms : float
        Wall-clock time for token generation in milliseconds.
    reconstruction_time_ms : float
        Wall-clock time for motion reconstruction in milliseconds.
    """

    text: str
    generated_tokens: Tuple[Tuple[int, ...], ...]
    motion_features: Optional[List[List[float]]] = None
    generation_time_ms: float = 0.0
    reconstruction_time_ms: float = 0.0

    @property
    def total_time_ms(self) -> float:
        """Total end-to-end inference time in milliseconds."""
        return self.generation_time_ms + self.reconstruction_time_ms

    @property
    def num_frames(self) -> int:
        """Number of generated motion frames (token sequence length)."""
        if not self.generated_tokens:
            return 0
        return len(self.generated_tokens[0])

    @property
    def has_motion(self) -> bool:
        """True if motion reconstruction was performed and features are available."""
        return self.motion_features is not None


# ---------------------------------------------------------------------------
# Dataset Analysis Types
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DatasetStats:
    """
    Summary statistics computed over the full dataset.

    Used during Phase 2 EDA and as input to preprocessing decisions
    (e.g., determining appropriate max_token_length for the config).

    Attributes
    ----------
    num_samples : int
        Total number of samples in the dataset.
    num_train : int
        Number of training split samples.
    num_val : int
        Number of validation split samples.
    num_test : int
        Number of test split samples.
    avg_sentence_tokens : float
        Average number of word-level tokens per sentence.
    avg_motion_seq_length : float
        Average length of the motion token sequence.
    max_motion_seq_length : int
        Maximum motion token sequence length observed.
    min_motion_seq_length : int
        Minimum motion token sequence length observed.
    gloss_vocab_size : int
        Number of unique gloss tokens across the dataset.
    token_value_range : Tuple[int, int]
        (min, max) of all observed token values, across all 6 RVQ layers.
    """

    num_samples: int
    num_train: int
    num_val: int
    num_test: int
    avg_sentence_tokens: float
    avg_motion_seq_length: float
    max_motion_seq_length: int
    min_motion_seq_length: int
    gloss_vocab_size: int
    token_value_range: Tuple[int, int]

    def summary(self) -> str:
        """Return a human-readable summary string of the dataset statistics."""
        return (
            f"DatasetStats(\n"
            f"  total={self.num_samples:,}  "
            f"train={self.num_train:,}  "
            f"val={self.num_val:,}  "
            f"test={self.num_test:,}\n"
            f"  avg_sentence_tokens={self.avg_sentence_tokens:.1f}\n"
            f"  motion_seq_length: "
            f"min={self.min_motion_seq_length}  "
            f"avg={self.avg_motion_seq_length:.1f}  "
            f"max={self.max_motion_seq_length}\n"
            f"  gloss_vocab_size={self.gloss_vocab_size:,}\n"
            f"  token_value_range={self.token_value_range}\n"
            f")"
        )
