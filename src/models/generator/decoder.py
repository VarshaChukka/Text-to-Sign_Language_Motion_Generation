"""
signmotionai.models.generator.decoder
=======================================
Autoregressive Transformer decoder for motion token generation.

Architecture
------------
::

    Decoder Input (shifted RVQ tokens)
            │
            ▼
    MotionTokenEmbedding + PositionalEncoding
            │
            ▼
    ─────────────────────────────────────────────
    │  Masked Multi-Head Self-Attention          │ × N layers
    │  Add & LayerNorm                           │
    │                                            │
    │  Multi-Head Cross-Attention (← encoder)   │
    │  Add & LayerNorm                           │
    │                                            │
    │  Feed-Forward Network                      │
    │  Add & LayerNorm                           │
    ─────────────────────────────────────────────
            │
            ▼
    Linear Projection → (batch, seq, vocab_size)

Design choices
--------------
- Uses ``nn.TransformerDecoder`` as the backbone to leverage PyTorch's
  fused SDPA kernel while keeping the code maintainable.
- Causal mask is generated fresh every forward call — it's cheap to create
  and guarantees correctness across varying sequence lengths.
- The output projection is **not** weight-tied to the embedding table
  (configurable via future extension if needed).
- Teacher forcing is supported naturally: pass ground-truth tokens as
  ``tgt`` during training, BOS token as the first ``tgt`` during inference.

Usage
-----
::

    from src.utils.config import ConfigLoader
    from src.models.generator.decoder import MotionTokenDecoder

    config = ConfigLoader.load()
    decoder = MotionTokenDecoder(config.model.generator)
    logits = decoder(
        tgt=shifted_tokens,            # (B, T)
        memory=encoder_hidden_states,  # (B, S, D_enc)
        memory_key_padding_mask=src_mask,
    )
    # logits: (B, T, vocab_size)
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import torch.nn as nn

from src.utils.config import GeneratorConfig
from src.utils.logging import get_logger
from src.models.generator.embeddings import (
    MotionTokenEmbedding,
    build_positional_encoding,
)

logger: logging.Logger = get_logger(__name__)


class MemoryProjection(nn.Module):
    """
    Optional linear projection to align encoder output dimension with
    decoder d_model.

    If ``encoder_dim == d_model``, this is an identity (no parameters added).

    Parameters
    ----------
    encoder_dim : int
        Dimensionality of encoder hidden states (e.g. 768 for T5-base).
    d_model : int
        Decoder model dimension.
    """

    def __init__(self, encoder_dim: int, d_model: int) -> None:
        super().__init__()
        if encoder_dim != d_model:
            self.proj: nn.Module = nn.Linear(encoder_dim, d_model, bias=False)
            logger.debug(
                "MemoryProjection: %d → %d (linear projection)", encoder_dim, d_model
            )
        else:
            self.proj = nn.Identity()
            logger.debug("MemoryProjection: identity (encoder_dim == d_model = %d)", d_model)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        return self.proj(memory)


class MotionTokenDecoder(nn.Module):
    """
    Autoregressive Transformer decoder.

    Takes a sequence of (shifted) RVQ motion tokens and encoder hidden states,
    and produces per-position logits over the token vocabulary for **one** RVQ
    layer at a time.

    Parameters
    ----------
    config : GeneratorConfig
        Full generator configuration.
    encoder_output_dim : int
        Dimensionality of the encoder's hidden states.  Used to build a linear
        projection if ``encoder_output_dim != config.d_model``.

    Attributes
    ----------
    d_model : int
    vocab_size : int
    num_decoder_layers : int
    """

    def __init__(
        self,
        config: GeneratorConfig,
        encoder_output_dim: int = 768,
    ) -> None:
        super().__init__()
        self.config = config
        self.d_model: int = config.d_model
        self.vocab_size: int = config.token_vocab_size
        self.num_decoder_layers: int = config.num_decoder_layers

        # --- Embedding layers ---
        self.token_embedding = MotionTokenEmbedding(config)
        self.positional_encoding = build_positional_encoding(config)

        # --- Encoder→Decoder dimension alignment ---
        self.memory_projection = MemoryProjection(encoder_output_dim, config.d_model)

        # --- Transformer decoder stack ---
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation=config.activation,
            norm_first=False,         # Post-norm as in original Transformer
            batch_first=True,         # (batch, seq, features) convention
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=config.num_decoder_layers,
            norm=nn.LayerNorm(config.d_model, eps=config.layer_norm_eps),
        )

        # --- Output projection ---
        self.output_projection = nn.Linear(config.d_model, config.token_vocab_size, bias=True)

        self._init_weights()

        logger.info(
            "MotionTokenDecoder: d_model=%d  heads=%d  layers=%d  vocab=%d  params=%s",
            config.d_model,
            config.nhead,
            config.num_decoder_layers,
            config.token_vocab_size,
            f"{sum(p.numel() for p in self.parameters()):,}",
        )

    # ------------------------------------------------------------------
    # Public forward
    # ------------------------------------------------------------------

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """
        Autoregressive decoder forward pass.

        Parameters
        ----------
        tgt : torch.Tensor
            Shape ``(batch, tgt_seq_len)`` — integer token IDs (shifted ground-
            truth tokens during teacher-forcing, or generated tokens during
            inference).
        memory : torch.Tensor
            Shape ``(batch, src_seq_len, encoder_output_dim)`` — encoder hidden
            states from the text encoder.
        tgt_key_padding_mask : Optional[torch.Tensor]
            Shape ``(batch, tgt_seq_len)``.  ``True`` at positions that should
            be *ignored* (padding tokens in the target sequence).
        memory_key_padding_mask : Optional[torch.Tensor]
            Shape ``(batch, src_seq_len)``.  ``True`` at positions that should
            be *ignored* (padding tokens in the source sequence).

            .. note::
                The encoder returns a mask of ``1`` for real tokens, ``0`` for
                padding. This is the **opposite** of the ``True==ignore``
                convention used by ``nn.TransformerDecoder``.  Callers should
                pass ``~attention_mask.bool()`` here (handled inside
                ``SignMotionGenerator.forward``).

        layer_idx : int
            Which RVQ layer's token embedding table to use when
            ``share_token_embeddings=False``.  Defaults to ``0``.

        Returns
        -------
        logits : torch.Tensor
            Shape ``(batch, tgt_seq_len, vocab_size)``.  Raw (un-normalised)
            log-probability scores.  Pass to ``nn.CrossEntropyLoss``.
        """
        tgt_seq_len = tgt.size(1)
        causal_mask = _make_causal_mask(tgt_seq_len, device=tgt.device)

        # Embed target tokens and add positional encoding
        x = self.token_embedding(tgt, layer_idx=layer_idx)          # (B, T, d_model)
        x = x + self.positional_encoding(tgt_seq_len)               # broadcast

        # Project encoder memory to d_model if needed
        memory_proj = self.memory_projection(memory)                 # (B, S, d_model)

        # Transformer decoder stack
        out = self.transformer_decoder(
            tgt=x,
            memory=memory_proj,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )                                                            # (B, T, d_model)

        logits = self.output_projection(out)                         # (B, T, vocab_size)
        return logits

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """
        Xavier uniform initialisation for linear layers;
        zero-fill biases; ones for layer-norm weights.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)


# ---------------------------------------------------------------------------
# Causal mask utility
# ---------------------------------------------------------------------------


def _make_causal_mask(size: int, device: torch.device) -> torch.Tensor:
    """
    Generate a square causal (upper-triangular) mask for self-attention.

    Positions with ``True`` are **ignored** by ``nn.MultiheadAttention``.
    The returned mask prevents each position from attending to future positions.

    Parameters
    ----------
    size : int
        Sequence length.
    device : torch.device

    Returns
    -------
    torch.Tensor
        Boolean tensor of shape ``(size, size)``.

    Example (size=4)::

        [[False, True,  True,  True ],
         [False, False, True,  True ],
         [False, False, False, True ],
         [False, False, False, False]]
    """
    mask = torch.triu(torch.ones(size, size, device=device, dtype=torch.bool), diagonal=1)
    return mask
