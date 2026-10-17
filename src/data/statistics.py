"""
signmotionai.data.statistics
==============================
Reusable dataset statistics utilities for SignMotionAI.

Responsibilities
----------------
- Compute the canonical :class:`src.types.DatasetStats` summary over a
  processed dataset (record counts, sequence-length distribution, gloss
  vocabulary size, observed token value range).
- Provide smaller focused utilities (vocabulary stats, sequence-length
  stats, token stats) that ``DatasetStats`` composes, so the same logic
  can be reused independently (e.g. by a future EDA notebook or the
  training script's max_token_length sanity check) without recomputing
  everything.
- Read-only: this module never modifies ``data/raw`` or ``data/processed``.

This module reuses the same data contracts as the rest of the pipeline
(``MotionSample`` via ``MotionDataset``) rather than re-parsing JSONL
records directly, so statistics always reflect exactly what training
code will see.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Sequence, Tuple

from src.data.dataset import MotionDataset, MotionDatasetItem
from src.types import DatasetStats
from src.utils.logging import get_logger

logger = get_logger(__name__)


class StatisticsError(Exception):
    """Raised when statistics cannot be computed (e.g. empty dataset)."""


# ---------------------------------------------------------------------------
# Focused Statistics Utilities
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SequenceLengthStats:
    """Summary of motion token sequence lengths across a set of items."""

    min_length: int
    max_length: int
    avg_length: float
    lengths: Tuple[int, ...]


def compute_sequence_length_stats(items: Sequence[MotionDatasetItem]) -> SequenceLengthStats:
    """
    Compute sequence-length statistics over token-bearing items.

    Parameters
    ----------
    items : Sequence[MotionDatasetItem]
        Items to summarize. Token-less items are ignored (a warning is
        logged if any are present, since they contribute no sequence
        length information).

    Raises
    ------
    StatisticsError
        If no token-bearing items are present.
    """
    token_items = [item for item in items if item.has_tokens]
    skipped = len(items) - len(token_items)
    if skipped:
        logger.warning(
            "compute_sequence_length_stats: skipped %d token-less item(s).", skipped
        )
    if not token_items:
        raise StatisticsError("No token-bearing items to compute sequence length stats from.")

    lengths = tuple(item.motion_sample.sequence_length for item in token_items)  # type: ignore[union-attr]
    return SequenceLengthStats(
        min_length=min(lengths),
        max_length=max(lengths),
        avg_length=sum(lengths) / len(lengths),
        lengths=lengths,
    )


@dataclasses.dataclass(frozen=True)
class TokenValueStats:
    """Summary of raw RVQ token values observed across a set of items."""

    min_value: int
    max_value: int
    unique_value_count: int


def compute_token_value_stats(items: Sequence[MotionDatasetItem]) -> TokenValueStats:
    """
    Compute the observed range and cardinality of RVQ token values.

    Iterates all 6 token layers of every token-bearing item.

    Raises
    ------
    StatisticsError
        If no token-bearing items are present.
    """
    token_items = [item for item in items if item.has_tokens]
    if not token_items:
        raise StatisticsError("No token-bearing items to compute token value stats from.")

    all_values: List[int] = []
    for item in token_items:
        for layer in item.motion_sample.all_token_layers:  # type: ignore[union-attr]
            all_values.extend(layer)

    unique_values = set(all_values)
    return TokenValueStats(
        min_value=min(all_values),
        max_value=max(all_values),
        unique_value_count=len(unique_values),
    )


@dataclasses.dataclass(frozen=True)
class VocabularyStats:
    """Summary of gloss vocabulary across a set of items."""

    gloss_vocab_size: int
    gloss_token_frequencies: Dict[str, int]


def compute_vocabulary_stats(items: Sequence[MotionDatasetItem]) -> VocabularyStats:
    """
    Compute gloss vocabulary size and per-token frequency.

    Gloss strings are split on whitespace to approximate individual gloss
    tokens (the same convention used in the Phase 2 EDA).

    Parameters
    ----------
    items : Sequence[MotionDatasetItem]
        Items to summarize. Works for both token-bearing and token-less
        items, since it only reads ``item.gloss``.
    """
    frequencies: Dict[str, int] = {}
    for item in items:
        for gloss_token in item.gloss.split():
            frequencies[gloss_token] = frequencies.get(gloss_token, 0) + 1
    return VocabularyStats(
        gloss_vocab_size=len(frequencies),
        gloss_token_frequencies=frequencies,
    )


def compute_avg_sentence_length(items: Sequence[MotionDatasetItem]) -> float:
    """
    Compute the average number of whitespace-separated word tokens per
    sentence across ``items``.

    This is a lightweight approximation of "word-piece tokens" suitable
    for quick EDA; a Phase 4+ training script using the actual text
    encoder tokenizer would compute a more precise figure if needed.
    """
    if not items:
        raise StatisticsError("No items to compute average sentence length from.")
    lengths = [len(item.sentence.split()) for item in items]
    return sum(lengths) / len(lengths)


# ---------------------------------------------------------------------------
# Composite Dataset Statistics
# ---------------------------------------------------------------------------


def compute_dataset_stats(
    train_dataset: MotionDataset,
    num_train: int,
    num_val: int,
    num_test: int,
) -> DatasetStats:
    """
    Compute the full :class:`src.types.DatasetStats` summary for a
    token-bearing training dataset.

    Parameters
    ----------
    train_dataset : MotionDataset
        The full (pre-split) processed training dataset.
    num_train : int
        Number of samples allocated to the training subset.
    num_val : int
        Number of samples allocated to the validation subset.
    num_test : int
        Number of samples in the separate inference-only test split
        (informational only — not summarized further here since it has
        no tokens; pass ``len(test_dataset)``).

    Returns
    -------
    DatasetStats

    Raises
    ------
    StatisticsError
        If ``train_dataset`` is empty or has no token-bearing items.
    """
    if len(train_dataset) == 0:
        raise StatisticsError("Cannot compute statistics for an empty dataset.")

    items = [train_dataset[i] for i in range(len(train_dataset))]

    seq_stats = compute_sequence_length_stats(items)
    token_stats = compute_token_value_stats(items)
    vocab_stats = compute_vocabulary_stats(items)
    avg_sentence_tokens = compute_avg_sentence_length(items)

    return DatasetStats(
        num_samples=len(train_dataset),
        num_train=num_train,
        num_val=num_val,
        num_test=num_test,
        avg_sentence_tokens=avg_sentence_tokens,
        avg_motion_seq_length=seq_stats.avg_length,
        max_motion_seq_length=seq_stats.max_length,
        min_motion_seq_length=seq_stats.min_length,
        gloss_vocab_size=vocab_stats.gloss_vocab_size,
        token_value_range=(token_stats.min_value, token_stats.max_value),
    )