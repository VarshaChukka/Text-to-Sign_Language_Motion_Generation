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
    base = list(range(seq_len))
    residual = [list(range(seq_len)) for _ in range(NUM_RVQ_LAYERS - 1)]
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