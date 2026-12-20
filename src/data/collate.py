"""
signmotionai.data.collate
===========================
Reusable batch collation for variable-length motion token sequences.

Responsibilities
----------------
- Dynamically pad variable-length RVQ token sequences within a batch to
  the batch's own maximum length (capped at ``max_seq_len`` if supplied —
  see below).
- Build boolean attention masks marking real vs. padded positions.
- Batch all 6 RVQ token layers together, ready for a future Transformer
  generator (batch-first tensors of shape ``(batch, seq_len)`` per layer).

Padding value
--------------
Uses ``src.constants.PAD_TOKEN_ID`` (currently ``512``) for token padding.
512 is deliberately outside the RVQ codebook [0, 511] so that:
  - Token ID 0 (a genuine motion code) is never confused with padding.
  - ``nn.CrossEntropyLoss(ignore_index=512)`` correctly ignores only
    pad positions and never suppresses real token-0 supervision.
  - ``nn.Embedding(padding_idx=512)`` zeroes only the pad row (512th),
    leaving all 512 real token embeddings fully trained.

Maximum sequence length (Issue 2 fix)
--------------------------------------
The generator's positional encoding is pre-computed for ``max_seq_len``
positions (default 512, from ``configs/base.yaml``
``model.generator.max_seq_length``).  Passing a batch whose
``max(seq_lengths)`` exceeds that limit would cause an index-out-of-range
error in ``SinusoidalPositionalEncoding.forward`` (or silently wrong output).

Strategy: **truncate, not drop**.
When ``max_seq_len`` is provided to :func:`collate_motion_batch`, any
sequence longer than ``max_seq_len`` is silently truncated to exactly
``max_seq_len`` tokens.  Based on the dataset audit:
  - 12,422 / 12,463 valid samples (99.7 %) are ≤ 512 tokens — no data lost.
  - 41 samples exceed 512 tokens; their first 512 tokens are retained.

Callers that want truncation should pass ``max_seq_len`` explicitly.  The
``build_train_dataloader`` / ``build_val_dataloader`` functions in
``dataloader.py`` wire this via ``functools.partial`` using the generator
configuration so training is always safe.
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional, Sequence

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
    max_seq_len: Optional[int] = None,
) -> MotionBatch:
    """
    Collate a list of :class:`MotionDatasetItem` into a padded ``MotionBatch``.

    Every item MUST carry RVQ tokens (``item.has_tokens``); this collate
    function is for training/evaluation batches, not inference-only
    (token-less) batches. Use :func:`collate_text_only_batch` for those.

    Sequence length is dynamic per batch: the longest sample in ``items``
    determines ``max_seq_len`` for this batch specifically (after optional
    truncation — see below).

    Parameters
    ----------
    items : Sequence[MotionDatasetItem]
        Items to collate, typically supplied by a ``DataLoader``.
    pad_token_id : int
        Token ID used to pad shorter sequences. Defaults to
        :data:`src.constants.PAD_TOKEN_ID` (512, outside the codebook).
    max_seq_len : Optional[int]
        If provided, any sequence whose ``sequence_length`` exceeds this
        value is **truncated** to exactly ``max_seq_len`` tokens before
        padding.  This prevents positional-encoding shape errors when the
        generator's ``max_seq_length`` is 512 and a handful of training
        samples are longer.

        Strategy rationale: truncation is preferred over dropping because
        the vast majority of each oversized sample's motion content is
        preserved (only the tail is lost).  Sequences that exactly equal
        ``max_seq_len`` are passed through unchanged.

        Set this to ``config.model.generator.max_seq_length`` in production
        training code (wired automatically by ``build_train_dataloader``).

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
    # Compute each sample's effective length: truncate to max_seq_len if given.
    seq_lengths = [
        (
            min(item.motion_sample.sequence_length, max_seq_len)  # type: ignore[union-attr]
            if max_seq_len is not None
            else item.motion_sample.sequence_length  # type: ignore[union-attr]
        )
        for item in items
    ]
    max_seq_in_batch = max(seq_lengths)

    tokens = torch.full(
        (batch_size, NUM_RVQ_LAYERS, max_seq_in_batch),
        fill_value=pad_token_id,
        dtype=torch.long,
    )
    attention_mask = torch.zeros((batch_size, max_seq_in_batch), dtype=torch.bool)

    sample_ids: List[str] = []
    sentences: List[str] = []
    glosses: List[str] = []

    for i, item in enumerate(items):
        sample = item.motion_sample
        assert sample is not None  # guaranteed by the `missing` check above
        seq_len = seq_lengths[i]  # already capped at max_seq_len

        for layer_idx, layer in enumerate(sample.all_token_layers):
            # layer[:seq_len] handles the truncation: if seq_len < len(layer)
            # only the first seq_len tokens are stored.
            tokens[i, layer_idx, :seq_len] = torch.tensor(
                layer[:seq_len], dtype=torch.long
            )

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