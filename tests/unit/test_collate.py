"""
tests/unit/test_collate.py
-----------------------------
Unit tests for src/data/collate.py.

Uses hand-built ``MotionDatasetItem`` instances (no filesystem needed —
collation operates purely on in-memory items), covering dynamic padding,
attention masks, and the token-less batch path.
"""

from __future__ import annotations

import torch
import pytest

from src.constants import NUM_RVQ_LAYERS, PAD_TOKEN_ID
from src.data.collate import (
    CollateError,
    MotionBatch,
    TextOnlyBatch,
    collate_motion_batch,
    collate_text_only_batch,
)
from src.data.dataset import MotionDatasetItem
from src.types import MotionSample


def _make_item(sample_id: str, seq_len: int) -> MotionDatasetItem:
    """Build an item with valid tokens [0, seq_len-1] modulo 510 (stays in motion-token range)."""
    # Use modulo 510 so tokens are always in [0, 509] regardless of seq_len.
    # This lets us build sequences longer than 512 without hitting the
    # token-value validation ceiling (max valid motion token is 509).
    base = [i % 510 for i in range(seq_len)]
    residual = [[i % 510 for i in range(seq_len)] for _ in range(NUM_RVQ_LAYERS - 1)]
    sample = MotionSample.from_lists(
        sentence=f"sentence {sample_id}",
        gloss=f"GLOSS {sample_id}",
        base_tokens=base,
        residual_tokens=residual,
        sample_id=sample_id,
    )
    return MotionDatasetItem(
        sample_id=sample_id, sentence=sample.sentence, gloss=sample.gloss, motion_sample=sample
    )


def _make_text_only_item(sample_id: str) -> MotionDatasetItem:
    return MotionDatasetItem(
        sample_id=sample_id, sentence=f"text {sample_id}", gloss="", motion_sample=None
    )


class TestCollateMotionBatch:
    def test_empty_batch_raises(self) -> None:
        with pytest.raises(CollateError):
            collate_motion_batch([])

    def test_token_less_item_raises(self) -> None:
        items = [_make_item("a", 3), _make_text_only_item("b")]
        with pytest.raises(CollateError, match="b"):
            collate_motion_batch(items)

    def test_single_item_batch_shape(self) -> None:
        batch = collate_motion_batch([_make_item("a", 4)])
        assert batch.tokens.shape == (1, NUM_RVQ_LAYERS, 4)
        assert batch.attention_mask.shape == (1, 4)

    def test_variable_length_batch_pads_to_max(self) -> None:
        items = [_make_item("a", 3), _make_item("b", 7), _make_item("c", 5)]
        batch = collate_motion_batch(items)
        assert batch.tokens.shape == (3, NUM_RVQ_LAYERS, 7)
        assert batch.attention_mask.shape == (3, 7)

    def test_attention_mask_marks_real_vs_padded_positions(self) -> None:
        items = [_make_item("a", 2), _make_item("b", 5)]
        batch = collate_motion_batch(items)
        # item "a" (index 0): first 2 positions real, rest padded
        assert batch.attention_mask[0, :2].all()
        assert not batch.attention_mask[0, 2:].any()
        # item "b" (index 1): all 5 positions real
        assert batch.attention_mask[1, :].all()

    def test_padded_positions_use_pad_token_id(self) -> None:
        items = [_make_item("a", 2), _make_item("b", 5)]
        batch = collate_motion_batch(items)
        padded_region = batch.tokens[0, :, 2:]
        assert (padded_region == PAD_TOKEN_ID).all()

    def test_sequence_lengths_recorded_correctly(self) -> None:
        items = [_make_item("a", 3), _make_item("b", 6)]
        batch = collate_motion_batch(items)
        assert batch.sequence_lengths.tolist() == [3, 6]

    def test_no_fixed_max_length_hardcoded(self) -> None:
        """A batch of only very long sequences should pad to their own max,
        not silently truncate to some hidden fixed maximum."""
        items = [_make_item("a", 500), _make_item("b", 400)]
        batch = collate_motion_batch(items)
        assert batch.tokens.shape[-1] == 500

    def test_sample_ids_and_text_preserved_in_order(self) -> None:
        items = [_make_item("x", 2), _make_item("y", 3)]
        batch = collate_motion_batch(items)
        assert batch.sample_ids == ["x", "y"]
        assert batch.sentences == ["sentence x", "sentence y"]
        assert batch.glosses == ["GLOSS x", "GLOSS y"]

    def test_len_matches_batch_size(self) -> None:
        items = [_make_item(str(i), 2) for i in range(4)]
        batch = collate_motion_batch(items)
        assert len(batch) == 4

    def test_layer_order_matches_all_token_layers(self) -> None:
        item = _make_item("a", 3)
        batch = collate_motion_batch([item])
        expected_layers = item.motion_sample.all_token_layers
        for layer_idx, expected in enumerate(expected_layers):
            actual = batch.tokens[0, layer_idx, :3].tolist()
            assert actual == list(expected)

    def test_to_moves_tensors_to_device(self) -> None:
        batch = collate_motion_batch([_make_item("a", 3)])
        moved = batch.to(torch.device("cpu"))
        assert moved.tokens.device == torch.device("cpu")
        assert isinstance(moved, MotionBatch)


class TestCollateTextOnlyBatch:
    def test_empty_batch_raises(self) -> None:
        with pytest.raises(CollateError):
            collate_text_only_batch([])

    def test_batches_text_only_items(self) -> None:
        items = [_make_text_only_item("a"), _make_text_only_item("b")]
        batch = collate_text_only_batch(items)
        assert isinstance(batch, TextOnlyBatch)
        assert batch.sample_ids == ["a", "b"]
        assert len(batch) == 2

    def test_accepts_token_bearing_items_too(self) -> None:
        """Text-only collation doesn't require token-less items — it simply
        ignores tokens if present, since it only reads sentence/gloss/id."""
        items = [_make_item("a", 3)]
        batch = collate_text_only_batch(items)
        assert batch.sample_ids == ["a"]


# ---------------------------------------------------------------------------
# Issue 1: PAD_TOKEN_ID is 512 — genuine token-0 must NOT be treated as pad
# ---------------------------------------------------------------------------

def _make_item_with_token_zero(sample_id: str, seq_len: int) -> MotionDatasetItem:
    """Build an item where the first position of every layer is genuinely 0."""
    # base_tokens starts at 0; residual layers also start at 0
    base = [0] + [i + 1 for i in range(seq_len - 1)]  # [0, 1, 2, ..., seq_len-1]
    residual = [[0] + [i + 1 for i in range(seq_len - 1)] for _ in range(NUM_RVQ_LAYERS - 1)]
    sample = MotionSample.from_lists(
        sentence=f"sentence {sample_id}",
        gloss=f"GLOSS {sample_id}",
        base_tokens=base,
        residual_tokens=residual,
        sample_id=sample_id,
    )
    return MotionDatasetItem(
        sample_id=sample_id, sentence=sample.sentence, gloss=sample.gloss, motion_sample=sample
    )


class TestPadTokenId:
    """Issue 1: PAD_TOKEN_ID is 512 — token 0 is a genuine motion code."""

    def test_pad_token_id_is_not_zero(self) -> None:
        """PAD_TOKEN_ID must be outside the codebook [0, 511]; currently 512."""
        assert PAD_TOKEN_ID == 512, (
            f"PAD_TOKEN_ID changed to {PAD_TOKEN_ID}. If it is inside [0, 511] "
            f"it will silently suppress genuine token-0 supervision."
        )

    def test_genuine_token_zero_stored_in_batch(self) -> None:
        """Token ID 0 appearing in real data must be stored as 0, not treated as pad."""
        item = _make_item_with_token_zero("z", 5)
        batch = collate_motion_batch([item])
        # Position 0 of every layer should be 0 (genuine token)
        for layer_idx in range(NUM_RVQ_LAYERS):
            assert batch.tokens[0, layer_idx, 0].item() == 0, (
                f"Layer {layer_idx}: expected token 0 at position 0, "
                f"got {batch.tokens[0, layer_idx, 0].item()}"
            )

    def test_genuine_token_zero_is_real_in_attention_mask(self) -> None:
        """Positions containing genuine token-0 must be marked real (True) in the mask."""
        item = _make_item_with_token_zero("z", 3)
        batch = collate_motion_batch([item])
        # All 3 positions are real, even position 0 which has token value 0
        assert batch.attention_mask[0, 0].item() is True, (
            "Position 0 (genuine token-0) was wrongly marked as padding in attention_mask."
        )
        assert batch.attention_mask[0, :3].all(), (
            "Not all real positions (including genuine token-0) are marked True."
        )

    def test_padded_positions_use_512(self) -> None:
        """Padded positions must be filled with PAD_TOKEN_ID = 512, not 0."""
        items = [_make_item("a", 2), _make_item("b", 5)]
        batch = collate_motion_batch(items)
        padded_region = batch.tokens[0, :, 2:]   # item "a" has only 2 real tokens
        assert (padded_region == 512).all(), (
            f"Padded positions should be 512, got unique values: "
            f"{padded_region.unique().tolist()}"
        )

    def test_token_zero_and_padding_coexist_in_same_batch(self) -> None:
        """A batch can have both genuine token-0 at real positions AND 512-padded positions
        without any confusion between the two."""
        item_short = _make_item_with_token_zero("short", 2)  # real tokens [0,1] + padding
        item_long = _make_item_with_token_zero("long", 5)    # real tokens [0,1,2,3,4]
        batch = collate_motion_batch([item_short, item_long])

        # Short item: positions 0 and 1 are real, 2-4 are padded (512)
        assert batch.tokens[0, 0, 0].item() == 0    # genuine token-0 preserved
        assert batch.tokens[0, 0, 1].item() == 1    # genuine token-1 preserved
        assert batch.tokens[0, 0, 2].item() == 512  # padding
        # Long item: all positions are real
        assert batch.tokens[1, 0, 0].item() == 0    # genuine token-0 preserved


# ---------------------------------------------------------------------------
# Issue 2: max_seq_len truncation at the 512-position boundary
# ---------------------------------------------------------------------------

class TestMaxSeqLenTruncation:
    """Issue 2: Sequences exceeding max_seq_len are truncated, not dropped."""

    def test_no_truncation_when_max_seq_len_is_none(self) -> None:
        """Without max_seq_len, sequences pad to the batch's own max (no change)."""
        items = [_make_item("a", 300), _make_item("b", 400)]
        batch = collate_motion_batch(items)
        assert batch.tokens.shape[-1] == 400
        assert batch.sequence_lengths.tolist() == [300, 400]

    def test_sequences_below_limit_unaffected(self) -> None:
        """Sequences shorter than max_seq_len pass through unchanged."""
        items = [_make_item("a", 100), _make_item("b", 200)]
        batch = collate_motion_batch(items, max_seq_len=512)
        assert batch.tokens.shape[-1] == 200
        assert batch.sequence_lengths.tolist() == [100, 200]

    def test_sequences_exactly_at_limit_unaffected(self) -> None:
        """A sequence of exactly max_seq_len tokens is not truncated."""
        items = [_make_item("a", 512)]
        batch = collate_motion_batch(items, max_seq_len=512)
        assert batch.tokens.shape[-1] == 512
        assert batch.sequence_lengths.tolist() == [512]
        # All 512 positions should be marked real
        assert batch.attention_mask[0, :].all()

    def test_long_sequence_truncated_to_max_seq_len(self) -> None:
        """Sequences exceeding max_seq_len are truncated to exactly max_seq_len tokens."""
        items = [_make_item("a", 600)]  # exceeds 512
        batch = collate_motion_batch(items, max_seq_len=512)
        assert batch.tokens.shape[-1] == 512
        assert batch.sequence_lengths.tolist() == [512]

    def test_truncation_preserves_first_tokens(self) -> None:
        """After truncation, the retained tokens are the first max_seq_len tokens."""
        seq_len = 600
        max_seq = 512
        items = [_make_item("a", seq_len)]
        batch = collate_motion_batch(items, max_seq_len=max_seq)
        # _make_item produces tokens [i % 510 for i in range(seq_len)]
        # After truncation to max_seq positions, we expect the first max_seq of those.
        for layer_idx in range(NUM_RVQ_LAYERS):
            expected = [i % 510 for i in range(max_seq)]
            actual = batch.tokens[0, layer_idx, :].tolist()
            assert actual == expected, f"Layer {layer_idx}: first {max_seq} tokens not preserved"

    def test_truncated_sequence_mask_is_all_real(self) -> None:
        """A truncated sequence should have all max_seq_len positions marked real."""
        items = [_make_item("a", 600)]
        batch = collate_motion_batch(items, max_seq_len=512)
        assert batch.attention_mask[0, :].all(), (
            "Truncated sequence should have all positions marked real "
            "(no padding needed since it fills the whole batch width)."
        )

    def test_mixed_batch_one_exceeds_limit(self) -> None:
        """In a mixed batch, only over-limit sequences are truncated; shorter ones pad normally."""
        items = [_make_item("short", 100), _make_item("long", 600)]
        batch = collate_motion_batch(items, max_seq_len=512)
        assert batch.tokens.shape[-1] == 512          # batch width is 512 (capped long)
        assert batch.sequence_lengths.tolist() == [100, 512]
        # Short item: positions 100..511 should be padded with PAD_TOKEN_ID
        assert (batch.tokens[0, :, 100:] == PAD_TOKEN_ID).all()
        # Long item: all 512 positions are real
        assert batch.attention_mask[1, :].all()

    def test_boundary_511_tokens_no_truncation(self) -> None:
        """511 tokens is just below the 512 limit — no truncation expected."""
        items = [_make_item("a", 511)]
        batch = collate_motion_batch(items, max_seq_len=512)
        assert batch.tokens.shape[-1] == 511
        assert batch.sequence_lengths.tolist() == [511]

    def test_boundary_513_tokens_truncated(self) -> None:
        """513 tokens is one over the 512 limit — must be truncated to 512."""
        items = [_make_item("a", 513)]
        batch = collate_motion_batch(items, max_seq_len=512)
        assert batch.tokens.shape[-1] == 512
        assert batch.sequence_lengths.tolist() == [512]