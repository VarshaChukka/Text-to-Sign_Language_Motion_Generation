"""
signmotionai.data.collate
===========================
Reusable batch collation for variable-length motion token sequences.

Responsibilities
----------------
- Dynamically pad variable-length RVQ token sequences within a batch to
  the batch's own maximum length (NOT a fixed/hardcoded maximum — the
  final max sequence length is a training-phase decision, per the
  pre-Phase-3 scope agreement).
- Build boolean attention masks marking real vs. padded positions.
- Batch all 6 RVQ token layers together, ready for a future Transformer
  generator (batch-first tensors of shape ``(batch, seq_len)`` per layer).
- Remain agnostic to *how* the final max sequence length will be chosen;
  callers may truncate before collation if a fixed max is later adopted.

Padding value
--------------
Uses ``src.constants.PAD_TOKEN_ID`` (currently ``0``) for token padding,
consistent with the rest of the codebase. As documented in
``docs/project_report.md`` (pre-Phase-3 issue #1), this value currently
overlaps the valid motion-token range ``[0, 509]``; the padding/attention
mask (not the raw token value) is therefore what training code MUST use
to distinguish real tokens from padding — never the token value alone.
This collate function produces that mask precisely so downstream code
never needs to infer padding from token values.
"""

from __future__ import annotations

import dataclasses
from typing import List, Sequence

import torch

from src.constants import NUM_RVQ_LAYERS, PAD_TOKEN_ID
from src.data.dataset import MotionDatasetItem


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class CollateError(Exception):
    """Raised when a batch cannot be collated (e.g. missing tokens)."""


# ---------------------------------------------------------------------------
# Batch Type
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MotionBatch:
    """
    A collated, padded batch of motion samples ready for model input.

    Attributes
    ----------
    sample_ids : List[str]
        Sample identifiers, in batch order.
    sentences : List[str]
        Raw input sentences, in batch order (tokenization by the text
        encoder's own tokenizer happens downstream, not here).
    glosses : List[str]
        Raw gloss strings, in batch order.
    tokens : torch.Tensor
        Padded RVQ token tensor of shape ``(batch, NUM_RVQ_LAYERS, max_seq_len)``,
        dtype ``torch.long``. Layer 0 is ``base_tokens``, layers 1-5 are the
        residual layers, matching ``MotionSample.all_token_layers`` order.
    attention_mask : torch.Tensor
        Boolean tensor of shape ``(batch, max_seq_len)``. ``True`` marks a
        real (non-padded) position; ``False`` marks padding. Shared across
        all 6 RVQ layers since they always share the same sequence length.
    sequence_lengths : torch.Tensor
        Long tensor of shape ``(batch,)`` with each sample's true
        (unpadded) sequence length.
    """

    sample_ids: List[str]
    sentences: List[str]
    glosses: List[str]
    tokens: torch.Tensor
    attention_mask: torch.Tensor
    sequence_lengths: torch.Tensor

    def __len__(self) -> int:
        return len(self.sample_ids)

    def to(self, device: torch.device) -> "MotionBatch":
        """Return a copy of this batch with all tensors moved to ``device``."""
        return dataclasses.replace(
            self,
            tokens=self.tokens.to(device),
            attention_mask=self.attention_mask.to(device),
            sequence_lengths=self.sequence_lengths.to(device),
        )

# ---------------------------------------------------------------------------
# Collate Function
# ---------------------------------------------------------------------------


def collate_motion_batch(
    items: Sequence[MotionDatasetItem],
    pad_token_id: int = PAD_TOKEN_ID,
) -> MotionBatch:
    """
    Collate a list of :class:`MotionDatasetItem` into a padded ``MotionBatch``.

    Every item MUST carry RVQ tokens (``item.has_tokens``); this collate
    function is for training/evaluation batches, not inference-only
    (token-less) batches. Use :func:`collate_text_only_batch` for those.

    Sequence length is dynamic per batch: the longest sample in ``items``
    determines ``max_seq_len`` for this batch specifically. No fixed
    maximum is hardcoded anywhere in this function.

    Parameters
    ----------
    items : Sequence[MotionDatasetItem]
        Items to collate, typically supplied by a ``DataLoader``.
    pad_token_id : int
        Token ID used to pad shorter sequences. Defaults to
        :data:`src.constants.PAD_TOKEN_ID`.

    Returns
    -------
    MotionBatch

    Raises
    ------
    CollateError
        If ``items`` is empty, or any item lacks tokens.
    """
    if not items:
        raise CollateError("Cannot collate an empty batch.")

    missing = [item.sample_id for item in items if not item.has_tokens]
    if missing:
        raise CollateError(
            f"collate_motion_batch requires every item to carry RVQ tokens. "
            f"Token-less sample_id(s): {missing}. "
            f"Use collate_text_only_batch for inference-only batches."
        )

    batch_size = len(items)
    seq_lengths = [item.motion_sample.sequence_length for item in items]  # type: ignore[union-attr]
    max_seq_len = max(seq_lengths)

    tokens = torch.full(
        (batch_size, NUM_RVQ_LAYERS, max_seq_len), fill_value=pad_token_id, dtype=torch.long
    )
    attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.bool)

    sample_ids: List[str] = []
    sentences: List[str] = []
    glosses: List[str] = []

    for i, item in enumerate(items):
        sample = item.motion_sample
        assert sample is not None  # guaranteed by the `missing` check above
        seq_len = sample.sequence_length

        for layer_idx, layer in enumerate(sample.all_token_layers):
            tokens[i, layer_idx, :seq_len] = torch.tensor(layer, dtype=torch.long)

        attention_mask[i, :seq_len] = True
        sample_ids.append(item.sample_id)
        sentences.append(item.sentence)
        glosses.append(item.gloss)

    return MotionBatch(
        sample_ids=sample_ids,
        sentences=sentences,
        glosses=glosses,
        tokens=tokens,
        attention_mask=attention_mask,
        sequence_lengths=torch.tensor(seq_lengths, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Text-Only Collate (inference-only batches)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TextOnlyBatch:
    """A collated batch with no motion tokens — sentences/glosses only."""

    sample_ids: List[str]
    sentences: List[str]
    glosses: List[str]

    def __len__(self) -> int:
        return len(self.sample_ids)


def collate_text_only_batch(items: Sequence[MotionDatasetItem]) -> TextOnlyBatch:
    """
    Collate a list of token-less :class:`MotionDatasetItem` (e.g. from an
    inference-only test split) into a ``TextOnlyBatch``.

    Parameters
    ----------
    items : Sequence[MotionDatasetItem]

    Raises
    ------
    CollateError
        If ``items`` is empty.
    """
    if not items:
        raise CollateError("Cannot collate an empty batch.")

    return TextOnlyBatch(
        sample_ids=[item.sample_id for item in items],
        sentences=[item.sentence for item in items],
        glosses=[item.gloss for item in items],
    )