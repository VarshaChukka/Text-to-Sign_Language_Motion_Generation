"""
signmotionai.data.preprocessor
================================
Raw dataset preprocessing for SignMotionAI.

Responsibilities
----------------
- Load ``train.csv`` / ``test.csv`` from ``data/raw/`` (never modifying it).
- Parse the six RVQ token-layer columns from their CSV string representation
  into sequences of ``int``.
- Clean gloss strings (strip trailing ``//`` delimiters).
- Validate every row via :mod:`src.data.validators` and drop malformed rows.
- Dynamically skip samples whose corresponding Motion-Features ``.npy``
  file is missing on disk (rather than hardcoding known-bad sample IDs).
- Write cleaned, validated output to ``data/processed/`` together with a
  manifest describing what was kept/dropped and why.

The raw dataset directory is never written to. All outputs are confined to
``config.data.processed_dir``.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from src.constants import (
    DATASET_ALL_TOKEN_COLS,
    DATASET_BASE_TOKEN_COL,
    DATASET_GLOSS_COL,
    DATASET_ID_COL_CANDIDATES,
    DATASET_RESIDUAL_COLS,
    DATASET_SENTENCE_COL,
    MOTION_FEATURES_EXTENSION,
    TOKEN_VOCAB_SIZE,
)
from src.data.validators import ValidationIssue, validate_non_empty_text, validate_row
from src.types import MotionSample
from src.utils.config import SignMotionConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class PreprocessingError(Exception):
    """Raised for unrecoverable preprocessing failures (e.g. missing raw CSV)."""


# ---------------------------------------------------------------------------
# Token / Text Parsing Helpers
# ---------------------------------------------------------------------------


def parse_token_column(value: Any) -> Tuple[int, ...]:
    """
    Parse a single RVQ token-layer cell into a tuple of ints.

    Motion-S token columns may be stored in several equivalent textual
    forms depending on how the CSV was exported. This function accepts:

      - A Python list literal string: ``"[1, 2, 3]"``
      - A JSON array string: ``"[1, 2, 3]"`` (same as above, handled by
        the same literal parser)
      - A whitespace- or comma-separated string of integers: ``"1 2 3"``
        or ``"1,2,3"``
      - An already-parsed sequence (``list``/``tuple`` of ``int``), passed
        through unchanged as a tuple — this supports callers who have
        already parsed the CSV with a custom converter.

    Parameters
    ----------
    value : Any
        Raw cell value from the CSV (``str``) or an already-parsed
        sequence of integers.

    Returns
    -------
    Tuple[int, ...]
        Parsed token sequence.

    Raises
    ------
    ValueError
        If the value cannot be interpreted as a sequence of integers.
    """
    if isinstance(value, (list, tuple)):
        return tuple(int(t) for t in value)

    if not isinstance(value, str):
        raise ValueError(f"Cannot parse token column of type {type(value).__name__}: {value!r}")

    text = value.strip()
    if not text:
        raise ValueError("Token column value is empty.")

    # Try a Python/JSON literal list first (e.g. "[1, 2, 3]").
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            return tuple(int(t) for t in parsed)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Could not parse token list literal: {text!r}") from exc

    # Fall back to whitespace/comma-separated integers.
    tokens = [t for t in re.split(r"[,\s]+", text) if t]
    if not tokens:
        raise ValueError(f"No tokens found in value: {text!r}")
    try:
        return tuple(int(t) for t in tokens)
    except ValueError as exc:
        raise ValueError(f"Non-integer token found in value: {text!r}") from exc


def clean_gloss(raw_gloss: str) -> str:
    """
    Normalize a raw gloss string.

    Currently applies the Phase 2 EDA decision: strip trailing ``//``
    delimiters (and surrounding whitespace) that appear in the raw
    Motion-S gloss column.

    Parameters
    ----------
    raw_gloss : str
        Raw gloss string as read from the CSV.

    Returns
    -------
    str
        Cleaned gloss string.
    """
    cleaned = raw_gloss.strip()
    cleaned = re.sub(r"(\s*//\s*)+$", "", cleaned).strip()
    return cleaned


# ---------------------------------------------------------------------------
# Per-Row Processing
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RowProcessingResult:
    """Outcome of processing a single raw dataset row."""

    sample: Optional[MotionSample]
    issues: List[ValidationIssue]
    dropped_reason: Optional[str] = None

    @property
    def kept(self) -> bool:
        return self.sample is not None


def process_row(
    raw_row: Dict[str, Any],
    sample_id: str,
    motion_features_dir: Optional[Path] = None,
    vocab_size: int = TOKEN_VOCAB_SIZE,
) -> RowProcessingResult:
    """
    Parse, clean, and validate a single raw dataset row.

    Parameters
    ----------
    raw_row : Dict[str, Any]
        Raw row as read from the CSV (values may still be strings).
    sample_id : str
        Row identifier (e.g. the CSV index or an explicit ID column),
        used both for error attribution and for locating the
        corresponding Motion-Features ``.npy`` file.
    motion_features_dir : Optional[Path]
        Directory containing per-sample ``.npy`` motion-feature files.
        If provided, rows whose ``{sample_id}.npy`` is missing are
        dropped dynamically (this is how the known-missing Motion-S
        feature files are handled, without hardcoding their IDs).
    vocab_size : int
        RVQ codebook size, forwarded to token-range validation.

    Returns
    -------
    RowProcessingResult
        Contains the resulting :class:`MotionSample` (if the row was kept)
        and every validation issue encountered.
    """
    issues: List[ValidationIssue] = []

    # 1. Dynamic missing-feature-file check (never hardcode sample IDs).
    if motion_features_dir is not None:
        feature_path = motion_features_dir / f"{sample_id}{MOTION_FEATURES_EXTENSION}"
        if not feature_path.exists():
            issue = ValidationIssue(
                code="missing_file",
                message=f"Motion-Features file not found: {feature_path}",
                sample_id=sample_id,
            )
            logger.warning("Dropping sample %s: %s", sample_id, issue)
            return RowProcessingResult(
                sample=None, issues=[issue], dropped_reason="missing_motion_features"
            )

    # 2. Parse token columns.
    try:
        base_tokens = parse_token_column(raw_row[DATASET_BASE_TOKEN_COL])
        residual_tokens = tuple(
            parse_token_column(raw_row[col]) for col in DATASET_RESIDUAL_COLS
        )
    except ValueError as exc:
        issue = ValidationIssue(
            code="token_parse_error", message=str(exc), sample_id=sample_id
        )
        logger.warning("Dropping sample %s: %s", sample_id, issue)
        return RowProcessingResult(sample=None, issues=[issue], dropped_reason="token_parse_error")

    # 3. Clean text fields.
    sentence = str(raw_row[DATASET_SENTENCE_COL]).strip()
    gloss = clean_gloss(str(raw_row[DATASET_GLOSS_COL]))

    # 4. Validate the parsed row.
    parsed_row: Dict[str, Any] = {
        DATASET_SENTENCE_COL: sentence,
        DATASET_GLOSS_COL: gloss,
        DATASET_BASE_TOKEN_COL: base_tokens,
        **{col: layer for col, layer in zip(DATASET_RESIDUAL_COLS, residual_tokens)},
    }
    result = validate_row(parsed_row, sample_id=sample_id, vocab_size=vocab_size)
    if not result.is_valid:
        for issue in result.issues:
            logger.warning("Dropping sample %s: %s", sample_id, issue)
        return RowProcessingResult(
            sample=None, issues=result.issues, dropped_reason="validation_failed"
        )

    # 5. Build the canonical MotionSample.
    sample = MotionSample(
        sentence=sentence,
        gloss=gloss,
        base_tokens=base_tokens,
        residual_tokens=residual_tokens,
        sample_id=sample_id,
    )
    return RowProcessingResult(sample=sample, issues=[])


# ---------------------------------------------------------------------------
# Text-Only Row Processing (inference-only splits, e.g. test.csv)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TextOnlyRecord:
    """
    A cleaned, validated (sentence, gloss) pair with no motion tokens.

    Used for inference-only splits (e.g. ``test.csv`` in the Motion-S
    dataset, which holds only the text inputs — RVQ tokens are the
    prediction target and are therefore absent). Distinct from
    ``MotionSample``, which requires tokens by design.
    """

    sample_id: str
    sentence: str
    gloss: str


def process_text_only_row(
    raw_row: Dict[str, Any], sample_id: str
) -> Tuple[Optional[TextOnlyRecord], List[ValidationIssue]]:
    """
    Clean and validate a single inference-only row (no token columns).

    Parameters
    ----------
    raw_row : Dict[str, Any]
        Raw row as read from the CSV. Must contain ``sentence``; ``gloss``
        is optional (some inference-only test sets omit ground-truth gloss).
    sample_id : str
        Row identifier for error attribution.

    Returns
    -------
    Tuple[Optional[TextOnlyRecord], List[ValidationIssue]]
        The cleaned record (or ``None`` if the row was dropped) and any
        issues encountered.
    """
    if DATASET_SENTENCE_COL not in raw_row:
        issue = ValidationIssue(
            code="missing_column",
            message=f"Required column '{DATASET_SENTENCE_COL}' is missing from the dataset.",
            sample_id=sample_id,
        )
        return None, [issue]

    sentence = str(raw_row[DATASET_SENTENCE_COL]).strip()
    issues = validate_non_empty_text(sentence, DATASET_SENTENCE_COL, sample_id)
    if issues:
        return None, issues

    raw_gloss = raw_row.get(DATASET_GLOSS_COL)
    gloss = clean_gloss(str(raw_gloss)) if raw_gloss not in (None, "", "nan") else ""

    return TextOnlyRecord(sample_id=sample_id, sentence=sentence, gloss=gloss), []


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PreprocessingManifest:
    """
    Summary of a single preprocessing run for one split (train/test).

    Written alongside the processed output so downstream phases (and
    humans) can see exactly what was kept, what was dropped, and why —
    without needing to re-run preprocessing or inspect logs.
    """

    split: str
    source_file: str
    id_column: Optional[str]
    num_raw_rows: int
    num_kept: int
    num_dropped: int
    dropped_reasons: Dict[str, int]
    dropped_ids_by_reason: Dict[str, List[str]]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------


class Preprocessor:
    """
    Orchestrates loading, cleaning, validating, and persisting one dataset
    split (train or test).

    All paths are derived from the supplied :class:`SignMotionConfig` —
    no path is ever hardcoded. The raw dataset directory
    (``config.data.raw_dir``) is only ever read, never written to.

    Parameters
    ----------
    config : SignMotionConfig
        Fully validated project configuration. ``config.data`` supplies
        ``raw_dir``, ``processed_dir``, ``train_filename``/``test_filename``,
        ``motion_features_subdir``, and the ``processed_*_filename`` fields.

    Examples
    --------
    >>> from src.utils.config import ConfigLoader
    >>> config = ConfigLoader.load()
    >>> preprocessor = Preprocessor(config)
    >>> manifest = preprocessor.run(split="train")
    >>> manifest.num_kept
    12464
    """

    def __init__(self, config: SignMotionConfig) -> None:
        self._config = config

    # -- Public API ---------------------------------------------------

    def run(
        self,
        split: str,
        id_column: Optional[str] = None,
    ) -> PreprocessingManifest:
        """
        Run the full preprocessing pipeline for one split.

        Parameters
        ----------
        split : str
            Logical split name: ``"train"`` or ``"test"``. Determines both
            the source CSV (``config.data.train_filename`` /
            ``test_filename``) and the processed output filename
            (``config.data.processed_train_filename`` / ``processed_test_filename``).
        id_column : Optional[str]
            Column in the raw CSV to use as the sample ID (used for the
            Motion-Features lookup and for error attribution). If not
            given, the first column found from
            :data:`src.constants.DATASET_ID_COL_CANDIDATES` (``"id"``,
            then ``"file_id"``) is used; if none of those are present
            either, the CSV row index is used instead.

        Returns
        -------
        PreprocessingManifest
            Summary of what was kept/dropped and why.

        Raises
        ------
        PreprocessingError
            If the raw CSV file does not exist, or ``split`` is invalid.
        """
        if split not in ("train", "test"):
            raise PreprocessingError(f"split must be 'train' or 'test'. Got {split!r}.")

        data_cfg = self._config.data
        raw_csv_path = data_cfg.train_csv_path if split == "train" else data_cfg.test_csv_path

        if not raw_csv_path.exists():
            raise PreprocessingError(
                f"Raw dataset file not found: {raw_csv_path}. "
                f"The raw dataset directory ({data_cfg.raw_dir_path}) must contain "
                f"this file; it is never created or modified by the preprocessor."
            )

        logger.info("Loading raw split '%s' from %s", split, raw_csv_path)
        # keep_default_na=False + na_filter=False: pandas treats empty cells as
        # NaN (a float) even with dtype=str, which would otherwise turn an
        # empty sentence into the literal string "nan" once str()-cast below,
        # silently defeating empty-value validation.
        df = pd.read_csv(raw_csv_path, dtype=str, keep_default_na=False, na_filter=False)

        resolved_id_column = self._resolve_id_column(df.columns, id_column)

        motion_features_dir = data_cfg.motion_features_dir_path
        if not motion_features_dir.exists():
            logger.warning(
                "Motion-Features directory not found at %s; "
                "skipping dynamic missing-feature-file checks.",
                motion_features_dir,
            )
            motion_features_dir = None

        token_columns_required = set(DATASET_ALL_TOKEN_COLS).issubset(df.columns)
        if split == "test" and token_columns_required:
            logger.info(
                "Test split has RVQ token columns present; "
                "processing as full MotionSample records (evaluation-with-ground-truth mode)."
            )
        elif split == "train" and not token_columns_required:
            raise PreprocessingError(
                f"Train split at {raw_csv_path} is missing required token columns "
                f"{DATASET_ALL_TOKEN_COLS}. Cannot build training samples without motion tokens."
            )

        samples: List[Union[MotionSample, TextOnlyRecord]] = []
        dropped_reasons: Dict[str, int] = {}
        dropped_ids_by_reason: Dict[str, List[str]] = {}

        for idx, row in df.iterrows():
            sample_id = (
                str(row[resolved_id_column])
                if resolved_id_column and resolved_id_column in df.columns
                else str(idx)
            )
            row_dict = row.to_dict()

            if token_columns_required:
                result = process_row(
                    raw_row=row_dict,
                    sample_id=sample_id,
                    motion_features_dir=motion_features_dir,
                    vocab_size=self._config.model.motion_codec.token_vocab_size,
                )
                if result.kept:
                    samples.append(result.sample)  # type: ignore[arg-type]
                    continue
                reason = result.dropped_reason or "unknown"
            else:
                # Inference-only split (no ground-truth tokens, e.g. test.csv):
                # sentence/gloss only, no MotionSample construction possible.
                text_record, issues = process_text_only_row(row_dict, sample_id)
                if text_record is not None:
                    samples.append(text_record)
                    continue
                for issue in issues:
                    logger.warning("Dropping sample %s: %s", sample_id, issue)
                reason = issues[0].code if issues else "unknown"

            dropped_reasons[reason] = dropped_reasons.get(reason, 0) + 1
            dropped_ids_by_reason.setdefault(reason, []).append(sample_id)

        manifest = PreprocessingManifest(
            split=split,
            source_file=str(raw_csv_path),
            id_column=resolved_id_column,
            num_raw_rows=len(df),
            num_kept=len(samples),
            num_dropped=len(df) - len(samples),
            dropped_reasons=dropped_reasons,
            dropped_ids_by_reason=dropped_ids_by_reason,
        )

        self._write_processed(split, samples, manifest)
        logger.info(
            "Preprocessing complete for split '%s': kept=%d dropped=%d",
            split,
            manifest.num_kept,
            manifest.num_dropped,
        )
        return manifest

    # -- Internal helpers ----------------------------------------------

    @staticmethod
    def _resolve_id_column(
        columns: Sequence[str], explicit_id_column: Optional[str]
    ) -> Optional[str]:
        """
        Determine which column identifies each row for auxiliary file lookup.

        Precedence: explicit override > first match in
        ``DATASET_ID_COL_CANDIDATES`` > None (caller falls back to row index).
        """
        if explicit_id_column is not None:
            return explicit_id_column
        for candidate in DATASET_ID_COL_CANDIDATES:
            if candidate in columns:
                return candidate
        return None

    def _write_processed(
        self,
        split: str,
        samples: Sequence[Union[MotionSample, TextOnlyRecord]],
        manifest: PreprocessingManifest,
    ) -> None:
        """
        Persist cleaned samples and the run manifest under
        ``config.data.processed_dir``. Never touches ``raw_dir``.
        """
        data_cfg = self._config.data
        processed_dir = data_cfg.processed_dir_path
        processed_dir.mkdir(parents=True, exist_ok=True)

        data_path = (
            data_cfg.processed_train_path if split == "train" else data_cfg.processed_test_path
        )
        with open(data_path, "w", encoding="utf-8") as f:
            for sample in samples:
                if isinstance(sample, MotionSample):
                    record: Dict[str, Any] = {
                        "sample_id": sample.sample_id,
                        "sentence": sample.sentence,
                        "gloss": sample.gloss,
                        "base_tokens": list(sample.base_tokens),
                        "residual_tokens": [list(layer) for layer in sample.residual_tokens],
                    }
                else:  # TextOnlyRecord
                    record = {
                        "sample_id": sample.sample_id,
                        "sentence": sample.sentence,
                        "gloss": sample.gloss,
                        "base_tokens": None,
                        "residual_tokens": None,
                    }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # One shared metadata file, keyed by split, so re-running one split
        # doesn't clobber the other split's manifest info.
        metadata_path = data_cfg.processed_metadata_path
        all_metadata: Dict[str, Any] = {}
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                all_metadata = json.load(f)
        all_metadata[split] = manifest.to_dict()
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(all_metadata, f, indent=2)

        logger.info("Wrote %d processed samples to %s", len(samples), data_path)
        logger.info("Wrote metadata to %s", metadata_path)