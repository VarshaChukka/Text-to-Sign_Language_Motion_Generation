"""
signmotionai.models.generator.embeddings
==========================================
Token and positional embedding layers for the motion token decoder.

This module provides three reusable embedding components:

1. ``MotionTokenEmbedding``:
   Looks up a learned embedding for each discrete RVQ token (vocab size 512).
   Supports an optional per-RVQ-layer embedding strategy and applies
   dropout + layer-norm after lookup.

2. ``SinusoidalPositionalEncoding``:
   Classic fixed sinusoidal encoding from Vaswani et al., 2017.  Added to
   token embeddings to inject position information.

3. ``LearnedPositionalEncoding``:
   Learnable position embedding table.  Selected by setting
   ``positional_encoding = "learned"`` in ``configs/base.yaml``.

All components are configurable through ``GeneratorConfig`` so no constant is
hardcoded in this file.

Usage
-----
::

    from src.utils.config import ConfigLoader
    from src.models.generator.embeddings import (
        MotionTokenEmbedding,
        SinusoidalPositionalEncoding,
        build_positional_encoding,
    )

    config = ConfigLoader.load()
    gcfg = config.model.generator

    token_emb = MotionTokenEmbedding(gcfg)
    pos_enc = build_positional_encoding(gcfg)

    # x: (batch, seq_len)  — integer token IDs
    embedded = token_emb(x) + pos_enc(x.size(1))
    # embedded: (batch, seq_len, d_model)
"""

from __future__ import annotations

import math
import logging
from typing import Optional

import torch
import torch.nn as nn

from src.constants import NUM_RVQ_LAYERS, PAD_TOKEN_ID, TOKEN_EMBEDDING_VOCAB_SIZE
from src.utils.config import GeneratorConfig
from src.utils.logging import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Token Embedding
# ---------------------------------------------------------------------------


class MotionTokenEmbedding(nn.Module):
    """
    Learnable embedding layer for discrete RVQ motion tokens.

    Each of the ``num_rvq_layers`` RVQ layers shares **one** embedding table
    by default (``share_token_embeddings=True``) or maintains **independent**
    tables (``share_token_embeddings=False``), controlled by config.

    The output is scaled by ``sqrt(d_model)`` (Vaswani et al., 2017) and
    followed by dropout.

    Parameters
    ----------
    config : GeneratorConfig
        Generator architecture hyperparameters.

    Notes
    -----
    The embedding table has ``TOKEN_EMBEDDING_VOCAB_SIZE`` rows (515) rather
    than ``TOKEN_VOCAB_SIZE`` (512) so that PAD (512), BOS (513), and EOS
    (514) are all valid indices.  ``PAD_TOKEN_ID`` is passed to
    ``nn.Embedding`` as ``padding_idx`` so PyTorch forces that row to the
    zero vector and excludes it from gradient updates.  The 512 genuine
    motion-token rows [0, 511] are unaffected — in particular token ID 0
    retains a learned, non-zero embedding.

    The **output projection** (in :class:`MotionTokenDecoder`) stays at
    exactly ``TOKEN_VOCAB_SIZE`` (512) classes because the generator only
    predicts genuine motion codes, never PAD / BOS / EOS.
    """

    def __init__(self, config: GeneratorConfig) -> None:
        super().__init__()
        self.d_model: int = config.d_model
        self.vocab_size: int = config.token_vocab_size
        self.num_layers: int = config.num_rvq_layers
        self.share: bool = config.share_token_embeddings
        self.scale: float = math.sqrt(config.d_model)

        if self.share:
            # All RVQ layers share one embedding table.
            # Table size = TOKEN_EMBEDDING_VOCAB_SIZE (= TOKEN_VOCAB_SIZE + 3 = 515)
            # covering genuine motion codes [0,511], PAD=512, BOS=513, EOS=514.
            # padding_idx=PAD_TOKEN_ID zeroes the PAD row and blocks its gradient.
            self.embedding = nn.Embedding(
                TOKEN_EMBEDDING_VOCAB_SIZE, self.d_model, padding_idx=PAD_TOKEN_ID
            )
        else:
            # Independent table per RVQ layer, same size argument as shared case.
            self.embeddings = nn.ModuleList(
                [
                    nn.Embedding(
                        TOKEN_EMBEDDING_VOCAB_SIZE, self.d_model, padding_idx=PAD_TOKEN_ID
                    )
                    for _ in range(self.num_layers)
                ]
            )

        self.dropout = nn.Dropout(p=config.dropout)
        self.layer_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)

        logger.debug(
            "MotionTokenEmbedding: vocab=%d  d_model=%d  shared=%s",
            self.vocab_size,
            self.d_model,
            self.share,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """
        Embed a batch of token sequences.

        Parameters
        ----------
        token_ids : torch.Tensor
            Shape ``(batch, seq_len)`` — integer token IDs ∈ [0, vocab_size).
        layer_idx : int
            Which RVQ layer's embedding table to use.  Only relevant when
            ``share_token_embeddings=False``.  Ignored otherwise.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, seq_len, d_model)``.
        """
        if self.share:
            x = self.embedding(token_ids)
        else:
            if not (0 <= layer_idx < self.num_layers):
                raise ValueError(
                    f"layer_idx must be in [0, {self.num_layers}). Got {layer_idx}."
                )
            x = self.embeddings[layer_idx](token_ids)

        x = x * self.scale          # scale as in original Transformer
        x = self.layer_norm(x)
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Sinusoidal Positional Encoding
# ---------------------------------------------------------------------------


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding (Vaswani et al., 2017).

    The encoding table is pre-computed up to ``max_len`` positions and stored
    as a non-trainable buffer.  At forward time, the first ``seq_len`` rows
    are sliced and added to the input embeddings.

    Parameters
    ----------
    d_model : int
        Embedding dimension (must match token embeddings).
    max_len : int
        Pre-computation length.  Sequences longer than this will raise at
        runtime.  Default is 4096 which is sufficient for any realistic
        motion sequence.
    dropout : float
        Dropout applied *after* adding positional encoding.
    """

    def __init__(
        self,
        d_model: int,
        max_len: int = 4096,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Build encoding table: shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )                                                                     # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)  — broadcast over batch
        self.register_buffer("pe", pe)

        logger.debug(
            "SinusoidalPositionalEncoding: d_model=%d  max_len=%d", d_model, max_len
        )

    def forward(self, seq_len: int) -> torch.Tensor:
        """
        Return positional encoding for the first ``seq_len`` positions.

        Parameters
        ----------
        seq_len : int
            Sequence length of the current batch.  Must be ≤ ``max_len``
            (the value passed at construction time; equals
            ``config.max_seq_length``, default 512).

            If ``seq_len`` exceeds ``max_len`` a ``ValueError`` is raised
            rather than silently producing a mismatched tensor.  In
            practice this path is unreachable during training because
            ``collate_motion_batch`` (wired by ``build_train_dataloader``)
            truncates every sequence to ``max_seq_length`` before it
            reaches the model.

        Returns
        -------
        torch.Tensor
            Shape ``(1, seq_len, d_model)``.  Broadcastable over batch.

        Raises
        ------
        ValueError
            If ``seq_len > max_len``.
        """
        max_len: int = self.pe.size(1)  # type: ignore[union-attr]
        if seq_len > max_len:
            raise ValueError(
                f"SinusoidalPositionalEncoding: seq_len ({seq_len}) exceeds "
                f"max_len ({max_len}).  Truncate the sequence to at most "
                f"max_len tokens before calling the model.  During training "
                f"this is handled automatically by collate_motion_batch with "
                f"max_seq_len=config.model.generator.max_seq_length."
            )
        pe: torch.Tensor = self.pe[:, :seq_len, :]  # type: ignore[index]
        return self.dropout(pe)


# ---------------------------------------------------------------------------
# Learned Positional Encoding
# ---------------------------------------------------------------------------


class LearnedPositionalEncoding(nn.Module):
    """
    Learnable position embedding table.

    A trainable ``nn.Embedding`` with ``max_len`` positions.  Positions
    are simply the integer indices ``[0, seq_len)``.

    Parameters
    ----------
    d_model : int
        Embedding dimension.
    max_len : int
        Maximum sequence length.
    dropout : float
        Dropout applied after lookup.
    """

    def __init__(self, d_model: int, max_len: int = 4096, dropout: float = 0.0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.max_len = max_len
        logger.debug("LearnedPositionalEncoding: d_model=%d  max_len=%d", d_model, max_len)

    def forward(self, seq_len: int) -> torch.Tensor:
        """
        Return learned positional embeddings for the first ``seq_len`` positions.

        Parameters
        ----------
        seq_len : int

        Returns
        -------
        torch.Tensor
            Shape ``(1, seq_len, d_model)``.
        """
        if seq_len > self.max_len:
            raise ValueError(
                f"seq_len ({seq_len}) exceeds max_len ({self.max_len}) "
                f"for LearnedPositionalEncoding."
            )
        positions = torch.arange(seq_len, device=self.embedding.weight.device).unsqueeze(0)
        return self.dropout(self.embedding(positions))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_positional_encoding(config: GeneratorConfig) -> nn.Module:
    """
    Construct a positional encoding module from configuration.

    Parameters
    ----------
    config : GeneratorConfig
        Reads ``positional_encoding`` (``"sinusoidal"`` | ``"learned"``) and
        ``max_seq_length``, ``dropout``, ``d_model``.

    Returns
    -------
    nn.Module
        Either ``SinusoidalPositionalEncoding`` or ``LearnedPositionalEncoding``.

    Raises
    ------
    ValueError
        If an unknown ``positional_encoding`` value is specified.
    """
    enc_type = config.positional_encoding
    if enc_type == "sinusoidal":
        return SinusoidalPositionalEncoding(
            d_model=config.d_model,
            max_len=config.max_seq_length,
            dropout=config.dropout,
        )
    if enc_type == "learned":
        return LearnedPositionalEncoding(
            d_model=config.d_model,
            max_len=config.max_seq_length,
            dropout=config.dropout,
        )
    raise ValueError(
        f"Unknown positional_encoding type: '{enc_type}'. "
        f"Expected 'sinusoidal' or 'learned'."
    )
