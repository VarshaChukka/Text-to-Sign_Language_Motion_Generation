"""
signmotionai.data.validators
=============================
Reusable validation utilities for the SignMotionAI data pipeline.

This module centralizes every structural/data-quality check used across
``preprocessor.py``, ``dataset.py``, and ``statistics.py`` so that
validation logic is defined exactly once and reused everywhere, rather
than re-implemented ad hoc in each consumer.

Design principles
------------------
- Every validator is a pure function: given inputs, it returns a list of
  :class:`ValidationIssue` describing what (if anything) is wrong. It never
  raises on a *data* problem — raising is reserved for programming errors
  (e.g. a required constant with an unexpected type).
- Callers decide what to do with issues (skip the row, log a warning, raise
  a hard error). This keeps the validators reusable in both "strict"
  contexts (raise immediately) and "tolerant" contexts (collect + skip
  malformed rows, as required for Phase 3 preprocessing).
- No I/O beyond checking for file existence — validators never open,
  parse, or mutate files.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.constants import (
    DATASET_ALL_TOKEN_COLS,
    DATASET_REQUIRED_COLS,
    NUM_RVQ_LAYERS,
    TOKEN_VOCAB_SIZE,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result Types
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ValidationIssue:
    """
    A single validation problem found in a row, file, or dataset.

    Attributes
    ----------
    code : str
        Short machine-readable identifier for the issue type
        (e.g. ``"missing_column"``, ``"token_out_of_range"``).
    message : str
        Human-readable description of the problem.
    sample_id : Optional[str]
        Identifier of the affected row/sample, if applicable.
    """

    code: str
    message: str
    sample_id: Optional[str] = None

    def __str__(self) -> str:
        prefix = f"[{self.sample_id}] " if self.sample_id else ""
        return f"{prefix}{self.code}: {self.message}"


@dataclasses.dataclass(frozen=True)
class ValidationResult:
    """
    Aggregated outcome of validating a single row or object.

    Attributes
    ----------
    is_valid : bool
        True if no issues were found.
    issues : List[ValidationIssue]
        All issues discovered, empty if ``is_valid`` is True.
    """

    is_valid: bool
    issues: List[ValidationIssue] = dataclasses.field(default_factory=list)

    @classmethod
    def ok(cls) -> "ValidationResult":
        """Convenience constructor for a passing result."""
        return cls(is_valid=True, issues=[])

    @classmethod
    def failed(cls, issues: Sequence[ValidationIssue]) -> "ValidationResult":
        """Convenience constructor for a failing result."""
        return cls(is_valid=len(issues) == 0, issues=list(issues))

    def merged_with(self, other: "ValidationResult") -> "ValidationResult":
        """Combine two results, keeping all issues from both."""
        combined_issues = list(self.issues) + list(other.issues)
        return ValidationResult(is_valid=len(combined_issues) == 0, issues=combined_issues)


# ---------------------------------------------------------------------------
# Schema Validation
# ---------------------------------------------------------------------------


def validate_required_columns(
    columns: Iterable[str],
    required: Sequence[str] = DATASET_REQUIRED_COLS,
) -> List[ValidationIssue]:
    """
    Check that all required dataset columns are present.

    Parameters
    ----------
    columns : Iterable[str]
        Column names actually present (e.g. ``df.columns``).
    required : Sequence[str]
        Column names that must be present. Defaults to
        :data:`src.constants.DATASET_REQUIRED_COLS`.

    Returns
    -------
    List[ValidationIssue]
        One issue per missing column. Empty if the schema is complete.
    """
    present = set(columns)
    missing = [col for col in required if col not in present]
    return [
        ValidationIssue(
            code="missing_column",
            message=f"Required column '{col}' is missing from the dataset.",
        )
        for col in missing
    ]


# ---------------------------------------------------------------------------
# Token Validation
# ---------------------------------------------------------------------------


def validate_token_range(
    tokens: Sequence[int],
    vocab_size: int = TOKEN_VOCAB_SIZE,
    sample_id: Optional[str] = None,
    layer_name: str = "tokens",
) -> List[ValidationIssue]:
    """
    Check that every token value lies in ``[0, vocab_size - 1]``.

    Parameters
    ----------
    tokens : Sequence[int]
        Token sequence to validate.
    vocab_size : int
        Size of the RVQ codebook. Defaults to
        :data:`src.constants.TOKEN_VOCAB_SIZE`.
    sample_id : Optional[str]
        Identifier of the sample being validated, for error attribution.
    layer_name : str
        Name of the token layer being validated (e.g. ``"base_tokens"``),
        used only for the error message.

    Returns
    -------
    List[ValidationIssue]
        A single issue listing all invalid values, or empty if all tokens
        are valid.
    """
    max_token = vocab_size - 1
    invalid = [t for t in tokens if not (0 <= t <= max_token)]
    if not invalid:
        return []
    preview = invalid[:5]
    suffix = "..." if len(invalid) > 5 else ""
    return [
        ValidationIssue(
            code="token_out_of_range",
            message=(
                f"{layer_name}: values must be in [0, {max_token}]. "
                f"Found invalid values: {preview}{suffix}"
            ),
            sample_id=sample_id,
        )
    ]


def validate_sequence_lengths(
    base_tokens: Sequence[int],
    residual_tokens: Sequence[Sequence[int]],
    expected_num_residual_layers: int = NUM_RVQ_LAYERS - 1,
    sample_id: Optional[str] = None,
) -> List[ValidationIssue]:
    """
    Check that all RVQ token layers share the same sequence length and
    that the expected number of residual layers is present.

    Parameters
    ----------
    base_tokens : Sequence[int]
        Coarsest RVQ token layer.
    residual_tokens : Sequence[Sequence[int]]
        Residual RVQ token layers.
    expected_num_residual_layers : int
        Number of residual layers expected. Defaults to
        ``NUM_RVQ_LAYERS - 1``.
    sample_id : Optional[str]
        Identifier of the sample being validated.

    Returns
    -------
    List[ValidationIssue]
        Issues describing any layer-count or length mismatches.
    """
    issues: List[ValidationIssue] = []

    if len(residual_tokens) != expected_num_residual_layers:
        issues.append(
            ValidationIssue(
                code="wrong_residual_layer_count",
                message=(
                    f"Expected {expected_num_residual_layers} residual token layers, "
                    f"got {len(residual_tokens)}."
                ),
                sample_id=sample_id,
            )
        )

    seq_len = len(base_tokens)
    for i, layer in enumerate(residual_tokens):
        if len(layer) != seq_len:
            issues.append(
                ValidationIssue(
                    code="sequence_length_mismatch",
                    message=(
                        f"residual_tokens[{i}] has length {len(layer)}, "
                        f"expected {seq_len} (same as base_tokens)."
                    ),
                    sample_id=sample_id,
                )
            )

    return issues


def validate_non_empty_sequence(
    tokens: Sequence[int],
    sample_id: Optional[str] = None,
    layer_name: str = "tokens",
) -> List[ValidationIssue]:
    """
    Check that a token sequence is not empty.

    An empty motion-token sequence cannot represent any motion and would
    silently produce degenerate batches (zero-length tensors) downstream.
    """
    if len(tokens) == 0:
        return [
            ValidationIssue(
                code="empty_sequence",
                message=f"{layer_name} must not be empty.",
                sample_id=sample_id,
            )
        ]
    return []


# ---------------------------------------------------------------------------
# Text Validation
# ---------------------------------------------------------------------------


def validate_non_empty_text(
    text: str,
    field_name: str,
    sample_id: Optional[str] = None,
) -> List[ValidationIssue]:
    """
    Check that a text field (sentence or gloss) is non-empty after stripping.
    """
    if not text or not text.strip():
        return [
            ValidationIssue(
                code="empty_text_field",
                message=f"'{field_name}' must not be empty.",
                sample_id=sample_id,
            )
        ]
    return []


# ---------------------------------------------------------------------------
# File Existence Validation
# ---------------------------------------------------------------------------


def validate_file_exists(
    path: Path,
    sample_id: Optional[str] = None,
    description: str = "file",
) -> List[ValidationIssue]:
    """
    Check that a required file exists on disk.

    Used to detect the known-missing Motion-Features ``.npy`` files (and
    any other unexpectedly-missing per-sample assets) without raising —
    the caller decides whether to skip the sample or treat it as fatal.

    Parameters
    ----------
    path : Path
        Path expected to exist.
    sample_id : Optional[str]
        Identifier of the sample being validated.
    description : str
        Human-readable description of what the file is, for the message.

    Returns
    -------
    List[ValidationIssue]
        Single ``"missing_file"`` issue if the path doesn't exist.
    """
    if not path.exists():
        return [
            ValidationIssue(
                code="missing_file",
                message=f"Expected {description} not found: {path}",
                sample_id=sample_id,
            )
        ]
    return []


# ---------------------------------------------------------------------------
# Row-Level Aggregate Validation
# ---------------------------------------------------------------------------


def validate_row(
    row: Dict[str, Any],
    sample_id: Optional[str] = None,
    vocab_size: int = TOKEN_VOCAB_SIZE,
) -> ValidationResult:
    """
    Run all applicable checks against a single parsed dataset row.

    Expects ``row`` to already have its token columns parsed into
    sequences of ``int`` (see :func:`src.data.preprocessor.parse_token_column`)
    rather than raw CSV strings.

    Parameters
    ----------
    row : Dict[str, Any]
        Parsed row with keys matching
        :data:`src.constants.DATASET_REQUIRED_COLS`
        (``sentence``, ``gloss``, and the six token-layer columns).
    sample_id : Optional[str]
        Row identifier for error attribution (e.g. the CSV index).
    vocab_size : int
        RVQ codebook size to validate token values against.

    Returns
    -------
    ValidationResult
        Aggregated result across all checks.
    """
    issues: List[ValidationIssue] = []

    issues += validate_required_columns(row.keys())
    if issues:
        # Missing columns make the remaining checks meaningless/unsafe.
        return ValidationResult.failed(issues)

    issues += validate_non_empty_text(row["sentence"], "sentence", sample_id)
    issues += validate_non_empty_text(row["gloss"], "gloss", sample_id)

    base_tokens = row[DATASET_ALL_TOKEN_COLS[0]]
    residual_tokens = [row[col] for col in DATASET_ALL_TOKEN_COLS[1:]]

    issues += validate_non_empty_sequence(base_tokens, sample_id, DATASET_ALL_TOKEN_COLS[0])
    issues += validate_sequence_lengths(base_tokens, residual_tokens, sample_id=sample_id)

    for col, layer in zip(DATASET_ALL_TOKEN_COLS, [base_tokens] + residual_tokens):
        issues += validate_token_range(layer, vocab_size, sample_id, layer_name=col)

    return ValidationResult.failed(issues)