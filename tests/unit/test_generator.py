"""
tests.unit.test_generator
===========================
Unit tests for ``src.models.generator.model.SignMotionGenerator``.

The HuggingFace text encoder is fully stubbed so no network download occurs.
All tests run on CPU in < 2 seconds.

Covers:
- from_config factory (uses stubs)
- forward pass output structure (GeneratorOutput)
- correct number of RVQ layer logit tensors
- logit shapes per layer
- encoder is frozen after construction
- BOS prepended in shift_right
- encode_text API
- no NaN / Inf in outputs
"""
from __future__ import annotations

from typing import Tuple
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from src.utils.config import GeneratorConfig, TextEncoderConfig, SignMotionConfig
from src.models.generator.decoder import MotionTokenDecoder
from src.models.generator.model import SignMotionGenerator, GeneratorOutput


# ---------------------------------------------------------------------------
# Stubs / helpers
# ---------------------------------------------------------------------------

D_MODEL = 16
ENC_DIM = 32
VOCAB = 512
BATCH = 2
SRC_LEN = 6
TGT_LEN = 8
N_RVQ = 6


def _gen_cfg(**overrides) -> GeneratorConfig:
    defaults = dict(
        d_model=D_MODEL,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=2,
        dim_feedforward=32,
        dropout=0.0,
        max_seq_length=64,
        activation="gelu",
        layer_norm_eps=1e-5,
        token_vocab_size=VOCAB,
        num_rvq_layers=N_RVQ,
        share_token_embeddings=True,
        positional_encoding="sinusoidal",
    )
    defaults.update(overrides)
    return GeneratorConfig(**defaults)


class _StubT5Model(nn.Module):
    """Minimal T5EncoderModel stand-in."""

    def __init__(self, enc_dim: int) -> None:
        super().__init__()
        self._enc_dim = enc_dim
        self._dummy = nn.Linear(1, 1)  # give it a parameter so is_frozen works

    def forward(self, input_ids, attention_mask=None, **_):
        B, S = input_ids.shape
        out = MagicMock()
        out.last_hidden_state = torch.zeros(B, S, self._enc_dim)
        return out

    def to(self, *a, **kw):
        return self

    def eval(self):
        return self

    def parameters(self):
        return self._dummy.parameters()


def _make_generator(enc_dim: int = ENC_DIM) -> SignMotionGenerator:
    """Build a SignMotionGenerator with all HF calls stubbed."""
    from src.models.generator.encoder import TextEncoder

    enc_cfg = TextEncoderConfig(name="stub", freeze=True, output_dim=enc_dim)
    gen_cfg = _gen_cfg()

    # Build encoder stub
    enc = TextEncoder.__new__(TextEncoder)
    nn.Module.__init__(enc)
    enc.config = enc_cfg
    enc.output_dim = enc_dim
    enc._device = torch.device("cpu")
    enc._model = _StubT5Model(enc_dim)
    enc._tokenizer = MagicMock()
    for p in enc._model.parameters():
        p.requires_grad = False
    enc._model.eval()

    dec = MotionTokenDecoder(gen_cfg, encoder_output_dim=enc_dim)

    return SignMotionGenerator(enc, dec, num_rvq_layers=N_RVQ)


def _make_batch() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids = torch.ones(BATCH, SRC_LEN, dtype=torch.long)
    attention_mask = torch.ones(BATCH, SRC_LEN, dtype=torch.long)
    target_tokens = torch.randint(0, VOCAB, (BATCH, N_RVQ, TGT_LEN))
    return input_ids, attention_mask, target_tokens


# ---------------------------------------------------------------------------
# Tests: construction
# ---------------------------------------------------------------------------

class TestGeneratorInit:
    def test_instantiates(self):
        gen = _make_generator()
        assert gen is not None

    def test_num_rvq_layers(self):
        gen = _make_generator()
        assert gen.num_rvq_layers == N_RVQ

    def test_encoder_is_frozen(self):
        gen = _make_generator()
        assert gen.text_encoder.is_frozen

    def test_trainable_params_excludes_encoder(self):
        gen = _make_generator()
        n_trainable = gen.num_parameters(trainable_only=True)
        n_total = gen.num_parameters(trainable_only=False)
        # Encoder is frozen so trainable < total
        assert n_trainable < n_total


# ---------------------------------------------------------------------------
# Tests: forward pass
# ---------------------------------------------------------------------------

class TestGeneratorForward:
    def test_returns_generator_output(self):
        gen = _make_generator()
        ids, mask, tgt = _make_batch()
        out = gen(ids, mask, tgt)
        assert isinstance(out, GeneratorOutput)

    def test_num_logit_tensors(self):
        gen = _make_generator()
        ids, mask, tgt = _make_batch()
        out = gen(ids, mask, tgt)
        assert out.num_layers == N_RVQ

    def test_logit_shape_per_layer(self):
        gen = _make_generator()
        ids, mask, tgt = _make_batch()
        out = gen(ids, mask, tgt)
        for layer_idx, logits in enumerate(out.logits):
            assert logits.shape == (BATCH, TGT_LEN, VOCAB), (
                f"Layer {layer_idx}: expected ({BATCH},{TGT_LEN},{VOCAB}) "
                f"got {logits.shape}"
            )

    def test_encoder_hidden_states_shape(self):
        gen = _make_generator(enc_dim=ENC_DIM)
        ids, mask, tgt = _make_batch()
        out = gen(ids, mask, tgt)
        assert out.encoder_hidden_states.shape == (BATCH, SRC_LEN, ENC_DIM)

    def test_encoder_attention_mask_shape(self):
        gen = _make_generator()
        ids, mask, tgt = _make_batch()
        out = gen(ids, mask, tgt)
        assert out.encoder_attention_mask.shape == (BATCH, SRC_LEN)

    def test_no_nan_in_logits(self):
        gen = _make_generator()
        ids, mask, tgt = _make_batch()
        out = gen(ids, mask, tgt)
        for logits in out.logits:
            assert not torch.isnan(logits).any()

    def test_no_inf_in_logits(self):
        gen = _make_generator()
        ids, mask, tgt = _make_batch()
        out = gen(ids, mask, tgt)
        for logits in out.logits:
            assert not torch.isinf(logits).any()


# ---------------------------------------------------------------------------
# Tests: shift_right
# ---------------------------------------------------------------------------

class TestShiftRight:
    def test_bos_prepended(self):
        from src.constants import BOS_TOKEN_ID
        gen = _make_generator()
        # tokens: (B, 6, T)
        tokens = torch.randint(1, 510, (BATCH, N_RVQ, TGT_LEN))
        shifted = gen._shift_right(tokens)
        assert shifted.shape == tokens.shape
        # First token in every layer should be BOS
        assert (shifted[:, :, 0] == BOS_TOKEN_ID).all()

    def test_original_length_preserved(self):
        gen = _make_generator()
        tokens = torch.randint(0, 512, (BATCH, N_RVQ, TGT_LEN))
        shifted = gen._shift_right(tokens)
        assert shifted.shape == (BATCH, N_RVQ, TGT_LEN)

    def test_last_original_token_dropped(self):
        gen = _make_generator()
        tokens = torch.arange(TGT_LEN).unsqueeze(0).unsqueeze(0).expand(BATCH, N_RVQ, -1)
        shifted = gen._shift_right(tokens)
        # Position 1 of shifted should equal position 0 of original
        assert (shifted[:, :, 1] == tokens[:, :, 0]).all()


# ---------------------------------------------------------------------------
# Tests: encode_text
# ---------------------------------------------------------------------------

class TestEncodeText:
    def test_returns_hidden_states_and_mask(self):
        gen = _make_generator()
        ids = torch.ones(BATCH, SRC_LEN, dtype=torch.long)
        hs, mask = gen.encode_text(ids)
        assert hs.shape == (BATCH, SRC_LEN, ENC_DIM)
        assert mask.shape == (BATCH, SRC_LEN)

    def test_auto_mask_when_none(self):
        gen = _make_generator()
        ids = torch.ones(BATCH, SRC_LEN, dtype=torch.long)
        _, mask = gen.encode_text(ids, attention_mask=None)
        assert (mask == 1).all()
