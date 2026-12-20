"""
tests.unit.test_encoder
========================
Unit tests for ``src.models.generator.encoder.TextEncoder``.

These tests do NOT download the real Flan-T5 weights.  Instead they:
1. Monkey-patch ``TextEncoder._load_model`` so no network call is made.
2. Replace the HuggingFace model with a tiny ``nn.Linear`` stub that
   produces the correct output shape.
3. Replace the tokenizer with a simple ``Mock`` that returns fixed tensors.

This means every test runs in < 1 second even on CPU with no internet.
"""
from __future__ import annotations

from typing import Tuple
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from src.utils.config import TextEncoderConfig


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

ENC_DIM = 32   # tiny output dim for all stubs
BATCH = 2
SEQ = 8


class _StubT5Model(nn.Module):
    """Minimal stand-in for T5EncoderModel."""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(10, output_dim)  # unused; only .parameters() matters
        self._output_dim = output_dim

    def forward(self, input_ids, attention_mask=None, **_kw):
        B, S = input_ids.shape
        last_hidden_state = torch.zeros(B, S, self._output_dim)
        out = MagicMock()
        out.last_hidden_state = last_hidden_state
        return out

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    def parameters(self):
        return self.proj.parameters()


def _stub_tokenizer(texts, padding, truncation, max_length, return_tensors):
    """Return fixed tokenizer output for ``BATCH`` texts of length ``SEQ``."""
    B = len(texts)
    return {
        "input_ids": torch.ones(B, SEQ, dtype=torch.long),
        "attention_mask": torch.ones(B, SEQ, dtype=torch.long),
    }


def _make_encoder(freeze: bool = True, output_dim: int = ENC_DIM) -> "TextEncoder":
    """Build a TextEncoder with all HuggingFace calls stubbed out."""
    from src.models.generator.encoder import TextEncoder

    cfg = TextEncoderConfig(name="stub-t5", freeze=freeze, output_dim=output_dim)
    enc = TextEncoder.__new__(TextEncoder)
    nn.Module.__init__(enc)
    enc.config = cfg
    enc.output_dim = output_dim
    enc._device = torch.device("cpu")
    enc._model = _StubT5Model(output_dim)
    enc._tokenizer = MagicMock(side_effect=_stub_tokenizer)
    # Manually apply freeze state
    if freeze:
        for p in enc._model.parameters():
            p.requires_grad = False
        enc._model.eval()
    return enc


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTextEncoderInit:
    def test_output_dim_set(self):
        enc = _make_encoder(output_dim=ENC_DIM)
        assert enc.output_dim == ENC_DIM

    def test_config_stored(self):
        enc = _make_encoder()
        assert enc.config.name == "stub-t5"


class TestEncoderFreeze:
    def test_is_frozen_when_freeze_true(self):
        enc = _make_encoder(freeze=True)
        assert enc.is_frozen

    def test_not_frozen_when_freeze_false(self):
        enc = _make_encoder(freeze=False)
        # _StubT5Model.proj has requires_grad=True by default
        assert not enc.is_frozen

    def test_num_parameters_returns_int(self):
        enc = _make_encoder()
        n = enc.num_parameters()
        assert isinstance(n, int) and n > 0

    def test_trainable_params_zero_when_frozen(self):
        enc = _make_encoder(freeze=True)
        assert enc.num_parameters(trainable_only=True) == 0

    def test_train_call_keeps_frozen_encoder_in_eval_mode(self):
        enc = _make_encoder(freeze=True)
        enc.train(True)
        assert enc.training is False
        assert enc._model.training is False

        enc_unfrozen = _make_encoder(freeze=False)
        enc_unfrozen.train(True)
        assert enc_unfrozen.training is True


class TestEncodeMethod:
    def test_returns_two_tensors(self):
        enc = _make_encoder()
        hs, mask = enc.encode(["hello", "world"])
        assert isinstance(hs, torch.Tensor)
        assert isinstance(mask, torch.Tensor)

    def test_hidden_state_shape(self):
        enc = _make_encoder()
        hs, mask = enc.encode(["hello", "world"])
        assert hs.shape == (BATCH, SEQ, ENC_DIM)

    def test_mask_shape(self):
        enc = _make_encoder()
        hs, mask = enc.encode(["hello", "world"])
        assert mask.shape == (BATCH, SEQ)

    def test_empty_texts_raises(self):
        enc = _make_encoder()
        with pytest.raises(ValueError, match="empty"):
            enc.encode([])


class TestForwardMethod:
    def test_forward_shape_matches_encode(self):
        enc = _make_encoder()
        ids = torch.ones(BATCH, SEQ, dtype=torch.long)
        mask = torch.ones(BATCH, SEQ, dtype=torch.long)
        hs, ret_mask = enc.forward(ids, mask)
        assert hs.shape == (BATCH, SEQ, ENC_DIM)
        assert ret_mask.shape == (BATCH, SEQ)

    def test_forward_creates_ones_mask_when_none(self):
        enc = _make_encoder()
        ids = torch.ones(BATCH, SEQ, dtype=torch.long)
        _, ret_mask = enc.forward(ids, None)
        assert ret_mask.shape == (BATCH, SEQ)
        assert (ret_mask == 1).all()
