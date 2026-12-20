"""
tests.unit.test_codebook
========================
Unit tests for ``src.models.motion_codec.codebook.MotionCodec``.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.utils.config import MotionCodecConfig
from src.models.motion_codec.codebook import MotionCodec
from src.models.generator.model import GeneratorOutput

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

BATCH = 2
NUM_LAYERS = 6
SEQ_LEN = 10
VOCAB_SIZE = 512
CODE_DIM = 256

def _make_config(**kwargs) -> MotionCodecConfig:
    defaults = dict(
        token_vocab_size=VOCAB_SIZE,
        num_rvq_layers=NUM_LAYERS,
        code_dim=CODE_DIM,
        pad_token_id=512,   # Must be outside the RVQ codebook [0, 511]; 512 is PAD_TOKEN_ID
    )
    defaults.update(kwargs)
    return MotionCodecConfig(**defaults)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMotionCodecInit:
    def test_instantiates(self):
        codec = MotionCodec(_make_config())
        assert codec is not None

    def test_correct_number_of_codebooks(self):
        codec = MotionCodec(_make_config(num_rvq_layers=4))
        assert len(codec.codebooks) == 4
        assert isinstance(codec.codebooks, nn.ModuleList)

    def test_pad_token_handled(self):
        codec = MotionCodec(_make_config(pad_token_id=512))
        # With padding_idx=512, the 512th row of the embedding table should be
        # the zero vector (nn.Embedding forces padding_idx row to zeros).
        assert codec.codebooks[0].weight[512].abs().max().item() == pytest.approx(0.0)


class TestMotionCodecForward:
    def test_output_shape(self):
        codec = MotionCodec(_make_config())
        tokens = torch.randint(0, VOCAB_SIZE, (BATCH, NUM_LAYERS, SEQ_LEN))
        out = codec(tokens)
        assert out.shape == (BATCH, SEQ_LEN, CODE_DIM)

    def test_output_dtype(self):
        codec = MotionCodec(_make_config())
        tokens = torch.randint(0, VOCAB_SIZE, (BATCH, NUM_LAYERS, SEQ_LEN))
        out = codec(tokens)
        assert out.dtype == torch.float32

    def test_invalid_num_layers_raises(self):
        codec = MotionCodec(_make_config(num_rvq_layers=6))
        # Pass 5 layers instead of 6
        tokens = torch.randint(0, VOCAB_SIZE, (BATCH, 5, SEQ_LEN))
        with pytest.raises(ValueError, match="configured for 6"):
            codec(tokens)

    def test_invalid_dims_raises(self):
        codec = MotionCodec(_make_config())
        tokens = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN)) # Missing layer dim
        with pytest.raises(ValueError, match="3 dimensions"):
            codec(tokens)

    def test_sums_embeddings(self):
        codec = MotionCodec(_make_config())
        # Make all codebooks return fixed values for predictability
        with torch.no_grad():
            for i in range(NUM_LAYERS):
                # Fill layer i with value i+1
                codec.codebooks[i].weight.fill_(i + 1)

        tokens = torch.ones((1, NUM_LAYERS, 1), dtype=torch.long)
        out = codec(tokens)
        # Expected sum: 1 + 2 + 3 + 4 + 5 + 6 = 21
        assert out[0, 0, 0].item() == pytest.approx(21.0)


class TestIntegrationWithGeneratorOutput:
    def test_takes_generator_logits_argmax(self):
        """
        Verify the codec can consume the argmaxed logits from GeneratorOutput.
        GeneratorOutput.logits is a list of 6 tensors of shape (B, T, V).
        """
        codec = MotionCodec(_make_config())

        # Simulate GeneratorOutput logits
        logits_list = [torch.randn(BATCH, SEQ_LEN, VOCAB_SIZE) for _ in range(NUM_LAYERS)]
        gen_out = GeneratorOutput(
            logits=logits_list,
            encoder_hidden_states=torch.zeros(1),
            encoder_attention_mask=torch.zeros(1)
        )

        # Taking argmax to get discrete tokens
        # shape of each element: (B, T)
        tokens_list = [logits.argmax(dim=-1) for logits in gen_out.logits]

        # Stack to (B, L, T)
        tokens = torch.stack(tokens_list, dim=1)

        out = codec(tokens)
        assert out.shape == (BATCH, SEQ_LEN, CODE_DIM)
