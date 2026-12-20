"""
tests.unit.test_embeddings
============================
Unit tests for ``src.models.generator.embeddings``.

All tests run on CPU with tiny dimensions (d_model=16) to remain fast.
"""
from __future__ import annotations

import math

import pytest
import torch

from src.utils.config import GeneratorConfig
from src.models.generator.embeddings import (
    MotionTokenEmbedding,
    SinusoidalPositionalEncoding,
    LearnedPositionalEncoding,
    build_positional_encoding,
)


# ---------------------------------------------------------------------------
# Shared config fixture
# ---------------------------------------------------------------------------

def _gen_cfg(**overrides) -> GeneratorConfig:
    """Return a minimal GeneratorConfig with optional overrides."""
    defaults = dict(
        d_model=16,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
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
SEQ = 10


# ---------------------------------------------------------------------------
# MotionTokenEmbedding
# ---------------------------------------------------------------------------

class TestMotionTokenEmbedding:
    def test_shared_output_shape(self):
        cfg = _gen_cfg(share_token_embeddings=True)
        emb = MotionTokenEmbedding(cfg)
        ids = torch.randint(0, 512, (BATCH, SEQ))
        out = emb(ids, layer_idx=0)
        assert out.shape == (BATCH, SEQ, cfg.d_model)

    def test_independent_output_shape(self):
        cfg = _gen_cfg(share_token_embeddings=False)
        emb = MotionTokenEmbedding(cfg)
        for layer in range(cfg.num_rvq_layers):
            ids = torch.randint(0, 512, (BATCH, SEQ))
            out = emb(ids, layer_idx=layer)
            assert out.shape == (BATCH, SEQ, cfg.d_model), f"Failed for layer {layer}"

    def test_invalid_layer_idx_raises(self):
        cfg = _gen_cfg(share_token_embeddings=False)
        emb = MotionTokenEmbedding(cfg)
        ids = torch.randint(0, 512, (BATCH, SEQ))
        with pytest.raises(ValueError, match="layer_idx"):
            emb(ids, layer_idx=99)

    def test_pad_token_is_zero_vector(self):
        from src.constants import PAD_TOKEN_ID
        cfg = _gen_cfg(share_token_embeddings=True)
        emb = MotionTokenEmbedding(cfg)
        emb.eval()  # disable dropout
        pad_ids = torch.full((1, 1), PAD_TOKEN_ID, dtype=torch.long)
        # Before layer_norm; we check the raw embedding table
        raw = emb.embedding(pad_ids)
        assert raw.abs().max().item() == pytest.approx(0.0)

    def test_scale_applied(self):
        """Output should be scaled by sqrt(d_model) before layer_norm."""
        cfg = _gen_cfg(d_model=16, dropout=0.0)
        emb = MotionTokenEmbedding(cfg)
        assert emb.scale == pytest.approx(math.sqrt(16))

    def test_output_dtype_float(self):
        cfg = _gen_cfg()
        emb = MotionTokenEmbedding(cfg)
        ids = torch.randint(0, 512, (BATCH, SEQ))
        out = emb(ids)
        assert out.dtype == torch.float32

    def test_num_independent_tables(self):
        cfg = _gen_cfg(share_token_embeddings=False)
        emb = MotionTokenEmbedding(cfg)
        assert len(emb.embeddings) == cfg.num_rvq_layers


# ---------------------------------------------------------------------------
# SinusoidalPositionalEncoding
# ---------------------------------------------------------------------------

class TestSinusoidalPositionalEncoding:
    def test_output_shape(self):
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=64, dropout=0.0)
        out = pe(SEQ)
        assert out.shape == (1, SEQ, 16)

    def test_adds_to_embedding(self):
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=64, dropout=0.0)
        emb = torch.zeros(BATCH, SEQ, 16)
        result = emb + pe(SEQ)
        assert result.shape == (BATCH, SEQ, 16)

    def test_different_positions_differ(self):
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=64, dropout=0.0)
        enc = pe(SEQ).squeeze(0)  # (SEQ, d_model)
        # No two positions should be identical
        for i in range(SEQ):
            for j in range(SEQ):
                if i != j:
                    assert not torch.allclose(enc[i], enc[j]), (
                        f"Positions {i} and {j} have identical encodings"
                    )

    def test_deterministic_no_dropout(self):
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=64, dropout=0.0)
        assert torch.allclose(pe(SEQ), pe(SEQ))

    def test_not_trainable(self):
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=64)
        assert sum(p.numel() for p in pe.parameters()) == 0


# ---------------------------------------------------------------------------
# LearnedPositionalEncoding
# ---------------------------------------------------------------------------

class TestLearnedPositionalEncoding:
    def test_output_shape(self):
        lpe = LearnedPositionalEncoding(d_model=16, max_len=64, dropout=0.0)
        out = lpe(SEQ)
        assert out.shape == (1, SEQ, 16)

    def test_exceeds_max_len_raises(self):
        lpe = LearnedPositionalEncoding(d_model=16, max_len=8)
        with pytest.raises(ValueError, match="max_len"):
            lpe(100)

    def test_is_trainable(self):
        lpe = LearnedPositionalEncoding(d_model=16, max_len=64)
        assert sum(p.numel() for p in lpe.parameters()) > 0


# ---------------------------------------------------------------------------
# build_positional_encoding factory
# ---------------------------------------------------------------------------

class TestBuildPositionalEncoding:
    def test_returns_sinusoidal(self):
        cfg = _gen_cfg(positional_encoding="sinusoidal")
        pe = build_positional_encoding(cfg)
        assert isinstance(pe, SinusoidalPositionalEncoding)

    def test_returns_learned(self):
        cfg = _gen_cfg(positional_encoding="learned")
        pe = build_positional_encoding(cfg)
        assert isinstance(pe, LearnedPositionalEncoding)

    def test_unknown_type_raises(self):
        cfg = _gen_cfg(positional_encoding="rotary")
        with pytest.raises(ValueError, match="rotary"):
            build_positional_encoding(cfg)
