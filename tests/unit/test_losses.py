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


class TestRVQCrossEntropyLossTokenZeroSupervision:
    """
    Issue 1: With PAD_TOKEN_ID=512 and ignore_index=512, genuine token-0
    positions must contribute to the training loss (they are NOT padding).
    """

    def test_token_zero_contributes_to_loss_with_correct_ignore_index(self):
        """When ignore_index=512 (correct), targets of value 0 generate loss."""
        loss_fn = RVQCrossEntropyLoss(ignore_index=512)
        # All targets are 0 (genuine motion token), logits predict class 1
        logits = [torch.zeros(BATCH, SEQ_LEN, VOCAB_SIZE) for _ in range(NUM_LAYERS)]
        targets = torch.zeros((BATCH, NUM_LAYERS, SEQ_LEN), dtype=torch.long)
        for i in range(NUM_LAYERS):
            logits[i][:, :, 1] = 100.0  # confident wrong prediction

        total_loss, _ = loss_fn(logits, targets)
        # Loss must be positive since token-0 targets are supervised and we
        # predict class 1 instead of class 0.
        assert total_loss.item() > 0.0, (
            "Token-0 positions should generate loss when ignore_index=512 "
            "(i.e. token-0 is NOT treated as padding)."
        )

    def test_only_pad_token_512_is_ignored(self):
        """Only positions with target == 512 should be excluded from the loss."""
        loss_fn = RVQCrossEntropyLoss(ignore_index=512)
        SEQ = 4  # short sequence: positions [0..3]
        # targets: position 0 has token 0 (real), position 3 has token 512 (pad)
        targets = torch.zeros((1, NUM_LAYERS, SEQ), dtype=torch.long)
        targets[:, :, 3] = 512  # last position is padding

        # Logits: predict class 0 correctly for positions 0-2, wrong for position 3
        logits = [torch.zeros(1, SEQ, VOCAB_SIZE) for _ in range(NUM_LAYERS)]
        for i in range(NUM_LAYERS):
            logits[i][:, :, 0] = 100.0  # predict class 0 everywhere

        total_loss, _ = loss_fn(logits, targets)
        # Positions 0-2 have target 0 and we predict 0 → near-zero loss.
        # Position 3 has target 512 → ignored (not counted).
        assert total_loss.item() == pytest.approx(0.0, abs=1e-4), (
            "Only positions with target == 512 should be ignored; "
            "positions with target == 0 should contribute to the loss "
            "when the prediction is also 0 (loss ≈ 0)."
        )

    def test_loss_zero_only_when_all_positions_are_pad_token_512(self):
        """If every target position is PAD (512), the loss should be exactly 0."""
        loss_fn = RVQCrossEntropyLoss(ignore_index=512)
        logits = [torch.randn(BATCH, SEQ_LEN, VOCAB_SIZE) for _ in range(NUM_LAYERS)]
        targets = torch.full(
            (BATCH, NUM_LAYERS, SEQ_LEN), fill_value=512, dtype=torch.long
        )
        total_loss, _ = loss_fn(logits, targets)
        assert total_loss.item() == pytest.approx(0.0), (
            "An all-padding batch (all targets == 512) should produce zero loss."
        )

    def test_regression_ignore_index_zero_would_have_dropped_token_zero(self):
        """
        Regression guard: proves the OLD bug.

        With ignore_index=0 (the old config), targets of value 0 are silently
        dropped — even when they represent genuine motion tokens.  The loss
        should be 0 because ALL positions have target 0 and all are ignored.

        This test documents the broken behaviour that was fixed.
        """
        loss_fn_broken = RVQCrossEntropyLoss(ignore_index=0)
        logits = [torch.zeros(BATCH, SEQ_LEN, VOCAB_SIZE) for _ in range(NUM_LAYERS)]
        targets = torch.zeros((BATCH, NUM_LAYERS, SEQ_LEN), dtype=torch.long)
        for i in range(NUM_LAYERS):
            logits[i][:, :, 1] = 100.0  # confidently wrong

        total_loss, _ = loss_fn_broken(logits, targets)
        # With ignore_index=0 the loss is 0 even though predictions are wrong.
        # This is WRONG behaviour that the fix (ignore_index=512) corrects.
        assert total_loss.item() == pytest.approx(0.0), (
            "Regression: ignore_index=0 drops all token-0 positions, "
            "producing 0 loss even with completely wrong predictions. "
            "This confirms the old bug was real."
        )

