"""
tests.unit.test_losses
========================
Unit tests for ``src.training.losses.RVQCrossEntropyLoss``.
"""
from __future__ import annotations

import pytest
import torch

from src.training.losses import RVQCrossEntropyLoss


BATCH = 2
SEQ_LEN = 10
VOCAB_SIZE = 512
NUM_LAYERS = 6


class TestRVQCrossEntropyLoss:
    def test_instantiates(self):
        loss_fn = RVQCrossEntropyLoss(ignore_index=0)
        assert loss_fn is not None

    def test_forward_returns_scalar_and_metrics(self):
        loss_fn = RVQCrossEntropyLoss()
        logits = [torch.randn(BATCH, SEQ_LEN, VOCAB_SIZE) for _ in range(NUM_LAYERS)]
        targets = torch.randint(0, VOCAB_SIZE, (BATCH, NUM_LAYERS, SEQ_LEN))

        total_loss, metrics = loss_fn(logits, targets)

        assert isinstance(total_loss, torch.Tensor)
        assert total_loss.ndim == 0  # scalar
        assert isinstance(metrics, dict)
        assert "loss_total" in metrics

    def test_metrics_contains_layer_losses(self):
        loss_fn = RVQCrossEntropyLoss()
        logits = [torch.randn(BATCH, SEQ_LEN, VOCAB_SIZE) for _ in range(NUM_LAYERS)]
        targets = torch.randint(0, VOCAB_SIZE, (BATCH, NUM_LAYERS, SEQ_LEN))

        _, metrics = loss_fn(logits, targets)
        for i in range(NUM_LAYERS):
            assert f"loss_layer_{i}" in metrics

    def test_layer_mismatch_raises(self):
        loss_fn = RVQCrossEntropyLoss()
        logits = [torch.randn(BATCH, SEQ_LEN, VOCAB_SIZE) for _ in range(5)] # Only 5 layers
        targets = torch.randint(0, VOCAB_SIZE, (BATCH, NUM_LAYERS, SEQ_LEN))

        with pytest.raises(ValueError, match="does not match"):
            loss_fn(logits, targets)

    def test_layer_weights_applied(self):
        loss_fn = RVQCrossEntropyLoss(layer_weights=[1.0, 0.5, 0.5, 0.1, 0.1, 0.1])
        logits = [torch.randn(BATCH, SEQ_LEN, VOCAB_SIZE) for _ in range(NUM_LAYERS)]
        targets = torch.randint(0, VOCAB_SIZE, (BATCH, NUM_LAYERS, SEQ_LEN))

        total_loss, metrics = loss_fn(logits, targets)

        # Verify manual weighted sum matches
        expected_total = sum(
            metrics[f"loss_layer_{i}"] * w
            for i, w in enumerate([1.0, 0.5, 0.5, 0.1, 0.1, 0.1])
        )
        assert total_loss.item() == pytest.approx(expected_total)

    def test_pad_tokens_ignored(self):
        loss_fn = RVQCrossEntropyLoss(ignore_index=0)
        # Perfect predictions except for padding index which is completely wrong
        logits = [torch.zeros(BATCH, SEQ_LEN, VOCAB_SIZE) for _ in range(NUM_LAYERS)]
        targets = torch.zeros((BATCH, NUM_LAYERS, SEQ_LEN), dtype=torch.long)

        # Make logits predict vocab index 1 perfectly everywhere
        for i in range(NUM_LAYERS):
            logits[i][:, :, 1] = 100.0

        # Target is 0 (PAD) everywhere
        # Since ignore_index=0, the loss should be 0.0 despite predicting 1
        total_loss, _ = loss_fn(logits, targets)
        assert total_loss.item() == pytest.approx(0.0)
