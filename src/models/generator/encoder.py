"""
signmotionai.models.generator.encoder
=======================================
Frozen Flan-T5 text encoder wrapper.

This module wraps the HuggingFace ``T5EncoderModel`` (Flan-T5 base by default)
and exposes a clean interface for extracting contextualised text representations
that the Transformer decoder cross-attends to.

Design principles
-----------------
- The encoder is loaded once and its parameters are **frozen immediately** to
  prevent gradient flow into the pre-trained weights during early training.
- Tokenization is bundled here so that callers pass raw strings and receive
  encoder hidden states — no tokenizer management leaks into callers.
- All configuration is sourced from ``TextEncoderConfig`` in
  ``src/utils/config.py``; no paths or model IDs are hardcoded.

Usage
-----
::

    from src.utils.config import ConfigLoader
    from src.models.generator.encoder import TextEncoder

    config = ConfigLoader.load()
    encoder = TextEncoder(config.model.text_encoder)
    hidden_states, attention_mask = encoder.encode(["Hello world"])
    # hidden_states: (batch, seq_len, output_dim)
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.utils.config import TextEncoderConfig
from src.utils.logging import get_logger

logger: logging.Logger = get_logger(__name__)


class TextEncoder(nn.Module):
    """
    Frozen Flan-T5 text encoder.

    Wraps a HuggingFace ``T5EncoderModel`` and exposes a single ``encode``
    method that accepts raw strings and returns encoder hidden states together
    with an attention mask suitable for cross-attention.

    Parameters
    ----------
    config : TextEncoderConfig
        Encoder hyperparameters (model name, output dim, freeze flag).
    device : Optional[torch.device]
        Device to move the encoder to. Defaults to ``cpu``.

    Attributes
    ----------
    config : TextEncoderConfig
    tokenizer : T5Tokenizer
    model : T5EncoderModel
    output_dim : int
    """

    def __init__(
        self,
        config: TextEncoderConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.output_dim: int = config.output_dim
        self._device: torch.device = device or torch.device("cpu")

        logger.info("Loading text encoder: %s", config.name)
        self._load_model()

        if config.freeze:
            self._freeze()
            logger.info("Text encoder parameters frozen (no gradients).")
        else:
            logger.warning(
                "Text encoder is NOT frozen — all parameters are trainable. "
                "This increases memory usage significantly."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(
        self,
        texts: list[str],
        max_length: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Tokenize a batch of sentences and return encoder hidden states.

        Parameters
        ----------
        texts : list[str]
            Raw input sentences. Must be non-empty strings.
        max_length : Optional[int]
            Maximum tokenization length. If ``None``, the tokenizer's model
            max length is used (usually 512 for T5).

        Returns
        -------
        hidden_states : torch.Tensor
            Shape ``(batch, src_seq_len, output_dim)``. The encoder's last
            hidden state for each token position.
        attention_mask : torch.Tensor
            Shape ``(batch, src_seq_len)``. ``1`` for real tokens, ``0`` for
            padding. Pass directly to the decoder as ``memory_key_padding_mask``
            after inverting (``~mask.bool()``).

        Raises
        ------
        ValueError
            If ``texts`` is empty.
        """
        if not texts:
            raise ValueError("TextEncoder.encode() received an empty list of texts.")

        encoding = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        input_ids: torch.Tensor = encoding["input_ids"].to(self._device)
        attention_mask: torch.Tensor = encoding["attention_mask"].to(self._device)

        with torch.no_grad() if self.config.freeze else torch.enable_grad():
            outputs = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        hidden_states: torch.Tensor = outputs.last_hidden_state  # (B, S, D)
        return hidden_states, attention_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass accepting pre-tokenized inputs.

        This overload allows the encoder to be used inside larger nn.Module
        graphs where tokenization has already been performed upstream.

        Parameters
        ----------
        input_ids : torch.Tensor
            Shape ``(batch, src_seq_len)``. Token IDs from the T5 tokenizer.
        attention_mask : Optional[torch.Tensor]
            Shape ``(batch, src_seq_len)``. ``1`` for real tokens, ``0`` for
            padding. If ``None``, all positions are treated as real.

        Returns
        -------
        hidden_states : torch.Tensor
            Shape ``(batch, src_seq_len, output_dim)``.
        attention_mask : torch.Tensor
            Shape ``(batch, src_seq_len)``. The mask passed in (or ones if
            ``None`` was given), returned for downstream convenience.
        """
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        with torch.no_grad() if self.config.freeze else torch.enable_grad():
            outputs = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        return outputs.last_hidden_state, attention_mask

    def train(self, mode: bool = True) -> "TextEncoder":
        """
        Keep the encoder strictly in evaluation mode when ``config.freeze`` is ``True``.

        PyTorch's ``nn.Module.train(True)`` propagates recursively to all
        submodules when ``SignMotionGenerator.train()`` is called. Without this
        override, Flan-T5 dropout layers would activate during training even
        when parameter gradients are disabled.
        """
        if self.config.freeze:
            return super().train(False)
        return super().train(mode)

    @property
    def is_frozen(self) -> bool:
        """``True`` if all encoder parameters are frozen (``requires_grad=False``)."""
        return all(not p.requires_grad for p in self._model.parameters())

    def num_parameters(self, trainable_only: bool = False) -> int:
        """Return total or trainable parameter count."""
        params = self._model.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Load the HuggingFace tokenizer and encoder model."""
        try:
            from transformers import T5EncoderModel, T5Tokenizer
        except ImportError as exc:
            raise ImportError(
                "The 'transformers' package is required for TextEncoder. "
                "Install it with: pip install transformers"
            ) from exc

        self._tokenizer = T5Tokenizer.from_pretrained(self.config.name)
        self._model = T5EncoderModel.from_pretrained(self.config.name)
        self._model = self._model.to(self._device)
        logger.debug(
            "TextEncoder loaded: %s  params=%s",
            self.config.name,
            f"{self.num_parameters():,}",
        )

    def _freeze(self) -> None:
        """Freeze all encoder parameters and lock evaluation mode."""
        for param in self._model.parameters():
            param.requires_grad = False
        self._model.eval()
        self.eval()
