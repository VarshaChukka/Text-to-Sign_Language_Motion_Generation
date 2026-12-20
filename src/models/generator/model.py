"""
signmotionai.models.generator.model
=====================================
Complete SignMotionGenerator: text → hierarchical RVQ motion tokens.

End-to-end data flow
--------------------
::

    Input batch (from Phase 3 DataLoader)
         │
         ▼ (text strings or pre-tokenized ids)
    TextEncoder  (Flan-T5, frozen)
         │  hidden_states: (B, S, 768)
         │  attention_mask: (B, S)
         ▼
    MotionTokenDecoder (×6 RVQ layers)
         │  tgt: (B, T)  ← shifted ground-truth tokens (teacher forcing)
         ▼
    logits_per_layer: List[(B, T, 512)]

The generator performs **6 independent decoder passes**, one per RVQ layer,
sharing the same encoder memory.  Each pass uses its own embedding table if
``share_token_embeddings=False``, otherwise all layers use the same table.

This is the *sequential* strategy described in ``__init__.py``.  A *parallel*
variant (all layers at once) can be added in a future iteration.

Usage (training loop, Phase 4.2)
----------------------------------
::

    from src.utils.config import ConfigLoader
    from src.models.generator.model import SignMotionGenerator

    config = ConfigLoader.load()
    model = SignMotionGenerator.from_config(config)

    # Forward pass using pre-tokenized ids from DataLoader
    logits = model(
        input_ids=batch.text_input_ids,        # (B, S)
        attention_mask=batch.text_attention_mask,  # (B, S)
        target_tokens=batch.tokens,            # (B, 6, T)
    )
    # logits: List of 6 tensors, each (B, T, 512)
    # Pass each to nn.CrossEntropyLoss with the corresponding target layer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from src.constants import BOS_TOKEN_ID, NUM_RVQ_LAYERS
from src.utils.config import SignMotionConfig, GeneratorConfig, TextEncoderConfig
from src.utils.logging import get_logger
from src.models.generator.encoder import TextEncoder
from src.models.generator.decoder import MotionTokenDecoder

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------


@dataclass
class GeneratorOutput:
    """
    Structured output from a ``SignMotionGenerator`` forward pass.

    Attributes
    ----------
    logits : List[torch.Tensor]
        Per-RVQ-layer logits.  Length = ``num_rvq_layers`` (6).
        Each tensor has shape ``(batch, tgt_seq_len, vocab_size)``.
    encoder_hidden_states : torch.Tensor
        Shape ``(batch, src_seq_len, encoder_output_dim)``.  The frozen text
        encoder's last hidden state.  Exposed for diagnostic purposes.
    encoder_attention_mask : torch.Tensor
        Shape ``(batch, src_seq_len)``.  ``1`` = real token, ``0`` = padding.
    """

    logits: List[torch.Tensor]
    encoder_hidden_states: torch.Tensor
    encoder_attention_mask: torch.Tensor

    @property
    def num_layers(self) -> int:
        """Number of RVQ layers in the output."""
        return len(self.logits)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class SignMotionGenerator(nn.Module):
    """
    Full Sequence-to-Sequence Transformer for RVQ motion token generation.

    Combines a frozen Flan-T5 text encoder with an autoregressive Transformer
    decoder to predict hierarchical RVQ token sequences from natural language.

    Parameters
    ----------
    text_encoder : TextEncoder
        Wrapped HuggingFace T5 encoder (frozen by default).
    decoder : MotionTokenDecoder
        Autoregressive Transformer decoder.
    num_rvq_layers : int
        Number of RVQ token layers to generate (6 for Motion-S dataset).

    Notes
    -----
    Use ``SignMotionGenerator.from_config(config)`` rather than constructing
    directly — the factory method wires all sub-modules consistently.
    """

    def __init__(
        self,
        text_encoder: TextEncoder,
        decoder: MotionTokenDecoder,
        num_rvq_layers: int = NUM_RVQ_LAYERS,
    ) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.decoder = decoder
        self.num_rvq_layers = num_rvq_layers

        logger.info(
            "SignMotionGenerator initialised: "
            "encoder=%s  decoder_layers=%d  rvq_layers=%d  "
            "total_trainable_params=%s",
            text_encoder.config.name,
            decoder.num_decoder_layers,
            num_rvq_layers,
            f"{self._count_trainable_params():,}",
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: SignMotionConfig) -> "SignMotionGenerator":
        """
        Construct a ``SignMotionGenerator`` from a ``SignMotionConfig``.

        Parameters
        ----------
        config : SignMotionConfig
            Full project configuration (loaded via ``ConfigLoader.load()``).

        Returns
        -------
        SignMotionGenerator
        """
        enc_cfg: TextEncoderConfig = config.model.text_encoder
        gen_cfg: GeneratorConfig = config.model.generator

        text_encoder = TextEncoder(enc_cfg)
        decoder = MotionTokenDecoder(
            config=gen_cfg,
            encoder_output_dim=enc_cfg.output_dim,
        )

        return cls(
            text_encoder=text_encoder,
            decoder=decoder,
            num_rvq_layers=gen_cfg.num_rvq_layers,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_tokens: torch.Tensor,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> GeneratorOutput:
        """
        Full forward pass (teacher-forced training mode).

        Parameters
        ----------
        input_ids : torch.Tensor
            Shape ``(batch, src_seq_len)``.  T5 tokenizer output token IDs for
            the input sentences.
        attention_mask : torch.Tensor
            Shape ``(batch, src_seq_len)``.  ``1`` = real token, ``0`` =
            padding.  Produced by the T5 tokenizer.
        target_tokens : torch.Tensor
            Shape ``(batch, num_rvq_layers, tgt_seq_len)``.  Ground-truth RVQ
            token sequences from the Phase 3 DataLoader.  These are shifted
            inside this method (BOS prepended, last token dropped) to form
            the decoder input.
        tgt_key_padding_mask : Optional[torch.Tensor]
            Shape ``(batch, tgt_seq_len)``.  ``True`` at padding positions of
            the **shifted** decoder input sequence (``True`` = ignore in
            ``nn.TransformerDecoder`` convention).

            If ``None`` the mask is derived automatically from
            ``target_tokens``: any position whose **layer-0** target token
            equals ``PAD_TOKEN_ID`` (512) is considered padding.  The mask
            is then shifted to match the decoder input (BOS prepended, last
            column dropped), so that BOS at position 0 is always real and
            the remaining positions reflect the true padding of the original
            sequence.

            Pass an explicit mask only when you have already computed and
            shifted it yourself (e.g. in custom inference pipelines).

        Returns
        -------
        GeneratorOutput
            Contains per-layer logits (list of ``(B, T, vocab_size)`` tensors),
            plus the encoder hidden states and attention mask for diagnostics.

        Notes
        -----
        The target sequence is shifted by one position (teacher forcing)::

            target:     [t0, t1, t2, ..., t_{T-1}]
            decoder in: [BOS, t0, t1, ..., t_{T-2}]
            decoder out / logits align with: [t0, t1, ..., t_{T-1}]

        The ``tgt_key_padding_mask`` for the decoder input therefore also
        shifts by one:

            target pad mask:       [False, False, ..., True, True]
            decoder input pad mask: [False, False, ..., True, True]
                                    ↑ BOS=real, rest follow target[0..T-2]
        """
        from src.constants import PAD_TOKEN_ID  # local import avoids circular

        # ── 1. Encode text ──────────────────────────────────────────────
        memory, src_mask = self.text_encoder.forward(input_ids, attention_mask)
        # memory: (B, S, enc_dim)   src_mask: (B, S)  1=real, 0=pad

        # Convert source mask to the "True=ignore" convention used by
        # nn.TransformerDecoder.  Padding positions become True.
        memory_key_padding_mask: torch.Tensor = ~src_mask.bool()  # (B, S)

        # ── 2. Prepare decoder input (teacher forcing) ───────────────────
        # target_tokens: (B, 6, T)
        decoder_input = self._shift_right(target_tokens)           # (B, 6, T)

        # ── 3. Build target key-padding mask if not provided ─────────────
        # Use layer-0 targets as the reference: if a position is PAD_TOKEN_ID
        # there, all RVQ layers share the same sequence length so it is padded
        # in every layer.
        #
        # After _shift_right, decoder position 0 is always BOS (real), and
        # decoder position i (i ≥ 1) corresponds to original target position
        # i-1.  The shifted mask is therefore:
        #   shifted_mask = [False | target_pad_mask[:, :-1]]
        # where False marks BOS as always real.
        if tgt_key_padding_mask is None:
            # target_pad_mask: (B, T)  True = pad position
            target_pad_mask = (target_tokens[:, 0, :] == PAD_TOKEN_ID)  # (B, T)
            # Shift: prepend one False column for BOS, drop the last column.
            bos_col = torch.zeros(
                target_pad_mask.size(0), 1,
                dtype=torch.bool,
                device=target_pad_mask.device,
            )
            tgt_key_padding_mask = torch.cat(
                [bos_col, target_pad_mask[:, :-1]], dim=1
            )  # (B, T)  True=ignore

        # ── 4. Decode each RVQ layer ─────────────────────────────────────
        all_logits: List[torch.Tensor] = []
        for layer_idx in range(self.num_rvq_layers):
            tgt_layer = decoder_input[:, layer_idx, :]             # (B, T)
            logits = self.decoder(
                tgt=tgt_layer,
                memory=memory,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                layer_idx=layer_idx,
            )                                                       # (B, T, vocab)
            all_logits.append(logits)

        return GeneratorOutput(
            logits=all_logits,
            encoder_hidden_states=memory,
            encoder_attention_mask=src_mask,
        )

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run only the text encoder.

        Useful for caching encoder outputs during inference or evaluation
        when the same sentence is decoded multiple times.

        Parameters
        ----------
        input_ids : torch.Tensor
            Shape ``(batch, src_seq_len)``.
        attention_mask : Optional[torch.Tensor]
            Shape ``(batch, src_seq_len)``.  Ones if ``None``.

        Returns
        -------
        hidden_states : torch.Tensor
            Shape ``(batch, src_seq_len, encoder_output_dim)``.
        attention_mask : torch.Tensor
            Shape ``(batch, src_seq_len)``.  ``1`` = real, ``0`` = pad.
        """
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        return self.text_encoder.forward(input_ids, attention_mask)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _shift_right(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Shift token sequences right by one and prepend BOS.

        Parameters
        ----------
        tokens : torch.Tensor
            Shape ``(batch, num_layers, seq_len)``.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, num_layers, seq_len)``.  BOS prepended, last
            token dropped.
        """
        bos = torch.full(
            (tokens.size(0), tokens.size(1), 1),
            fill_value=BOS_TOKEN_ID,
            dtype=tokens.dtype,
            device=tokens.device,
        )
        return torch.cat([bos, tokens[:, :, :-1]], dim=2)

    def _count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Return total or trainable parameter count across the full model."""
        if trainable_only:
            return self._count_trainable_params()
        return sum(p.numel() for p in self.parameters())
