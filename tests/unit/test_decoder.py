"""
tests.unit.test_decoder
=========================
Unit tests for ``src.models.generator.decoder``.

Tests cover:
- Causal mask correctness
- Output tensor shape
- Memory projection (encoder dim ≠ d_model)
- Key-padding mask pass-through
- Layer-idx routing for independent embeddings
- Weight initialisation (no NaN / Inf)
"""
from __future__ import annotations

import pytest
import torch

from src.utils.config import GeneratorConfig
from src.models.generator.decoder import MotionTokenDecoder, _make_causal_mask


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gen_cfg(**overrides) -> GeneratorConfig:
    defaults = dict(
        d_model=16,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=2,
        dim_feedforward=32,
        dropout=0.0,
        max_seq_length=64,
        activation="gelu",
        layer_norm_eps=1e-5,
        token_vocab_size=512,
        num_rvq_layers=6,
        share_token_embeddings=True,
        positional_encoding="sinusoidal",
    )
    defaults.update(overrides)
    return GeneratorConfig(**defaults)


BATCH = 2
TGT_LEN = 8
SRC_LEN = 6
ENC_DIM = 32   # encoder output dim (different from d_model=16 → tests projection)


def _make_decoder(enc_dim: int = ENC_DIM, **cfg_overrides) -> MotionTokenDecoder:
    return MotionTokenDecoder(_gen_cfg(**cfg_overrides), encoder_output_dim=enc_dim)


def _make_inputs(
    batch: int = BATCH,
    tgt_len: int = TGT_LEN,
    src_len: int = SRC_LEN,
    enc_dim: int = ENC_DIM,
):
    tgt = torch.randint(0, 512, (batch, tgt_len))
    memory = torch.randn(batch, src_len, enc_dim)
    return tgt, memory


# ---------------------------------------------------------------------------
# Causal mask
# ---------------------------------------------------------------------------

class TestCausalMask:
    def test_shape(self):
        mask = _make_causal_mask(5, device=torch.device("cpu"))
        assert mask.shape == (5, 5)

    def test_dtype_bool(self):
        mask = _make_causal_mask(4, device=torch.device("cpu"))
        assert mask.dtype == torch.bool

    def test_upper_triangular_is_true(self):
        mask = _make_causal_mask(4, device=torch.device("cpu"))
        # Above the diagonal should be True (masked / ignored)
        assert mask[0, 1].item() is True
        assert mask[0, 3].item() is True

    def test_diagonal_and_below_false(self):
        mask = _make_causal_mask(4, device=torch.device("cpu"))
        assert mask[0, 0].item() is False
        assert mask[3, 3].item() is False
        assert mask[2, 1].item() is False

    def test_size_one(self):
        mask = _make_causal_mask(1, device=torch.device("cpu"))
        assert mask.shape == (1, 1)
        assert mask[0, 0].item() is False


# ---------------------------------------------------------------------------
# MotionTokenDecoder construction
# ---------------------------------------------------------------------------

class TestDecoderInit:
    def test_instantiates(self):
        dec = _make_decoder()
        assert dec is not None

    def test_vocab_size(self):
        dec = _make_decoder()
        assert dec.vocab_size == 512

    def test_has_memory_projection(self):
        dec = _make_decoder(enc_dim=ENC_DIM)
        # enc_dim(32) != d_model(16) → linear projection
        assert hasattr(dec, "memory_projection")

    def test_identity_projection_when_same_dim(self):
        dec = _make_decoder(enc_dim=16)  # enc_dim == d_model
        import torch.nn as nn
        assert isinstance(dec.memory_projection.proj, nn.Identity)

    def test_has_output_projection(self):
        dec = _make_decoder()
        assert dec.output_projection.out_features == 512


# ---------------------------------------------------------------------------
# Forward pass — shape
# ---------------------------------------------------------------------------

class TestDecoderForward:
    def test_output_shape(self):
        dec = _make_decoder()
        tgt, memory = _make_inputs()
        logits = dec(tgt, memory)
        assert logits.shape == (BATCH, TGT_LEN, 512)

    def test_output_is_float(self):
        dec = _make_decoder()
        tgt, memory = _make_inputs()
        logits = dec(tgt, memory)
        assert logits.dtype == torch.float32

    def test_no_nan_in_output(self):
        dec = _make_decoder()
        tgt, memory = _make_inputs()
        logits = dec(tgt, memory)
        assert not torch.isnan(logits).any()

    def test_no_inf_in_output(self):
        dec = _make_decoder()
        tgt, memory = _make_inputs()
        logits = dec(tgt, memory)
        assert not torch.isinf(logits).any()

    def test_single_batch_item(self):
        dec = _make_decoder()
        tgt, memory = _make_inputs(batch=1)
        logits = dec(tgt, memory)
        assert logits.shape == (1, TGT_LEN, 512)

    def test_single_token_sequence(self):
        dec = _make_decoder()
        tgt, memory = _make_inputs(tgt_len=1)
        logits = dec(tgt, memory)
        assert logits.shape == (BATCH, 1, 512)


# ---------------------------------------------------------------------------
# Padding masks
# ---------------------------------------------------------------------------

class TestPaddingMasks:
    def test_src_padding_mask_accepted(self):
        dec = _make_decoder()
        tgt, memory = _make_inputs()
        mem_mask = torch.zeros(BATCH, SRC_LEN, dtype=torch.bool)
        mem_mask[:, -2:] = True   # last 2 positions are padding
        logits = dec(tgt, memory, memory_key_padding_mask=mem_mask)
        assert logits.shape == (BATCH, TGT_LEN, 512)

    def test_tgt_padding_mask_accepted(self):
        dec = _make_decoder()
        tgt, memory = _make_inputs()
        tgt_mask = torch.zeros(BATCH, TGT_LEN, dtype=torch.bool)
        tgt_mask[:, -2:] = True
        logits = dec(tgt, memory, tgt_key_padding_mask=tgt_mask)
        assert logits.shape == (BATCH, TGT_LEN, 512)


# ---------------------------------------------------------------------------
# Layer index routing
# ---------------------------------------------------------------------------

class TestLayerIdxRouting:
    def test_layer_idx_0_to_5_independent(self):
        dec = _make_decoder(share_token_embeddings=False)
        tgt, memory = _make_inputs()
        for i in range(6):
            logits = dec(tgt, memory, layer_idx=i)
            assert logits.shape == (BATCH, TGT_LEN, 512)
