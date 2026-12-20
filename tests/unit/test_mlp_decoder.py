"""
tests.unit.test_mlp_decoder
=============================
Unit tests for ``src.models.motion_decoder.mlp_decoder.MLPMotionDecoder``.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.utils.config import MotionDecoderConfig, MLPDecoderConfig
from src.models.motion_decoder.mlp_decoder import MLPMotionDecoder

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

BATCH = 2
SEQ_LEN = 10
INPUT_DIM = 256
OUTPUT_DIM = 668

def _make_config(**kwargs) -> MotionDecoderConfig:
    defaults = dict(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        architecture="mlp",
        normalize_output=False,
        clamp_output=False,
        output_activation=None,
    )
    mlp_defaults = dict(
        hidden_dims=[512, 512],
        dropout=0.0,
        activation="gelu",
        use_layer_norm=False,
    )

    # split out mlp specific kwargs
    mlp_kwargs = {k: v for k, v in kwargs.items() if k in mlp_defaults}
    for k in mlp_kwargs:
        del kwargs[k]

    mlp_defaults.update(mlp_kwargs)
    defaults.update(kwargs)

    defaults["mlp"] = MLPDecoderConfig(**mlp_defaults)

    return MotionDecoderConfig(**defaults)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMLPMotionDecoderInit:
    def test_instantiates(self):
        decoder = MLPMotionDecoder(_make_config())
        assert decoder is not None

    def test_correct_number_of_layers(self):
        # 2 hidden layers means:
        # L1: Linear, Act
        # L2: Linear, Act
        # L3: Linear (output)
        # Total 5 modules in Sequential
        decoder = MLPMotionDecoder(_make_config(hidden_dims=[128, 128]))
        # 128 -> Linear, GELU
        # 128 -> Linear, GELU
        # output -> Linear
        assert len(decoder.network) == 5

    def test_layer_norm_included(self):
        decoder = MLPMotionDecoder(_make_config(use_layer_norm=True, hidden_dims=[128]))
        has_ln = any(isinstance(m, nn.LayerNorm) for m in decoder.network)
        assert has_ln

    def test_dropout_included(self):
        decoder = MLPMotionDecoder(_make_config(dropout=0.5, hidden_dims=[128]))
        has_drop = any(isinstance(m, nn.Dropout) for m in decoder.network)
        assert has_drop

    def test_activation_selection(self):
        decoder = MLPMotionDecoder(_make_config(activation="relu", hidden_dims=[128]))
        has_relu = any(isinstance(m, nn.ReLU) for m in decoder.network)
        assert has_relu


class TestMLPMotionDecoderForward:
    def test_output_shape(self):
        decoder = MLPMotionDecoder(_make_config())
        x = torch.randn(BATCH, SEQ_LEN, INPUT_DIM)
        out = decoder(x)
        assert out.shape == (BATCH, SEQ_LEN, OUTPUT_DIM)

    def test_output_dtype(self):
        decoder = MLPMotionDecoder(_make_config())
        x = torch.randn(BATCH, SEQ_LEN, INPUT_DIM)
        out = decoder(x)
        assert out.dtype == torch.float32

    def test_normalization(self):
        decoder = MLPMotionDecoder(_make_config(normalize_output=True))
        x = torch.randn(BATCH, SEQ_LEN, INPUT_DIM)
        out = decoder(x)
        norms = torch.norm(out, p=2, dim=-1)
        # Check if all norms are approximately 1.0
        assert torch.allclose(norms, torch.ones_like(norms))

    def test_clamping(self):
        decoder = MLPMotionDecoder(_make_config(clamp_output=True))
        # Force huge output by manually modifying last layer weight
        with torch.no_grad():
            decoder.network[-1].weight.fill_(100.0)
            decoder.network[-1].bias.fill_(100.0)

        x = torch.ones(BATCH, SEQ_LEN, INPUT_DIM)
        out = decoder(x)
        assert out.max().item() <= 10.0

    def test_output_activation(self):
        decoder = MLPMotionDecoder(_make_config(output_activation="tanh"))
        x = torch.randn(BATCH, SEQ_LEN, INPUT_DIM)
        out = decoder(x)
        assert out.max().item() <= 1.0
        assert out.min().item() >= -1.0
