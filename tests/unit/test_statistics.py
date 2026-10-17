"""
tests/unit/test_statistics.py
--------------------------------
Unit tests for src/data/statistics.py.

Uses hand-built MotionDatasetItem lists for the focused utilities (no
filesystem needed) and the real Preprocessor + synthetic raw dataset
fixture for the composite compute_dataset_stats() integration test.
"""

from __future__ import annotations

import pytest

from src.data.dataset import MotionDataset, MotionDatasetItem
from src.data.preprocessor import Preprocessor
from src.data.statistics import (
    StatisticsError,
    compute_avg_sentence_length,
    compute_dataset_stats,
    compute_sequence_length_stats,
    compute_token_value_stats,
    compute_vocabulary_stats,
)
from src.types import MotionSample


def _make_item(sample_id: str, seq_len: int, sentence: str = "a b c", gloss: str = "G1 G2") -> MotionDatasetItem:
    base = list(range(seq_len))
    residual = [list(range(seq_len)) for _ in range(5)]
    sample = MotionSample.from_lists(sentence, gloss, base, residual, sample_id=sample_id)
    return MotionDatasetItem(sample_id=sample_id, sentence=sentence, gloss=gloss, motion_sample=sample)


def _make_text_only_item(sample_id: str, sentence: str, gloss: str = "") -> MotionDatasetItem:
    return MotionDatasetItem(sample_id=sample_id, sentence=sentence, gloss=gloss, motion_sample=None)


class TestComputeSequenceLengthStats:
    def test_basic_min_max_avg(self) -> None:
        items = [_make_item("a", 3), _make_item("b", 7), _make_item("c", 5)]
        stats = compute_sequence_length_stats(items)
        assert stats.min_length == 3
        assert stats.max_length == 7
        assert stats.avg_length == pytest.approx(5.0)
        assert stats.lengths == (3, 7, 5)

    def test_ignores_token_less_items(self) -> None:
        items = [_make_item("a", 4), _make_text_only_item("b", "hi")]
        stats = compute_sequence_length_stats(items)
        assert stats.lengths == (4,)

    def test_all_token_less_raises(self) -> None:
        with pytest.raises(StatisticsError):
            compute_sequence_length_stats([_make_text_only_item("a", "hi")])

    def test_empty_list_raises(self) -> None:
        with pytest.raises(StatisticsError):
            compute_sequence_length_stats([])


class TestComputeTokenValueStats:
    def test_min_max_and_unique_count(self) -> None:
        items = [_make_item("a", 3)]  # tokens 0,1,2 across all 6 layers
        stats = compute_token_value_stats(items)
        assert stats.min_value == 0
        assert stats.max_value == 2
        assert stats.unique_value_count == 3

    def test_aggregates_across_items(self) -> None:
        items = [_make_item("a", 2), _make_item("b", 5)]
        stats = compute_token_value_stats(items)
        assert stats.min_value == 0
        assert stats.max_value == 4

    def test_all_token_less_raises(self) -> None:
        with pytest.raises(StatisticsError):
            compute_token_value_stats([_make_text_only_item("a", "hi")])


class TestComputeVocabularyStats:
    def test_counts_unique_gloss_tokens(self) -> None:
        items = [
            _make_item("a", 2, gloss="HELLO WORLD"),
            _make_item("b", 2, gloss="HELLO THERE"),
        ]
        stats = compute_vocabulary_stats(items)
        assert stats.gloss_vocab_size == 3  # HELLO, WORLD, THERE
        assert stats.gloss_token_frequencies["HELLO"] == 2
        assert stats.gloss_token_frequencies["WORLD"] == 1

    def test_works_with_text_only_items(self) -> None:
        items = [_make_text_only_item("a", "hi", gloss="X Y"), _make_text_only_item("b", "yo", gloss="Y Z")]
        stats = compute_vocabulary_stats(items)
        assert stats.gloss_vocab_size == 3

    def test_empty_list_returns_zero_vocab(self) -> None:
        stats = compute_vocabulary_stats([])
        assert stats.gloss_vocab_size == 0


class TestComputeAvgSentenceLength:
    def test_average_word_count(self) -> None:
        items = [
            _make_text_only_item("a", "one two three"),
            _make_text_only_item("b", "one two"),
        ]
        assert compute_avg_sentence_length(items) == pytest.approx(2.5)

    def test_empty_list_raises(self) -> None:
        with pytest.raises(StatisticsError):
            compute_avg_sentence_length([])


class TestComputeDatasetStatsIntegration:
    """End-to-end test using the real Preprocessor + synthetic fixture."""

    def test_full_pipeline_stats(self, phase3_config, synthetic_raw_dataset) -> None:
        Preprocessor(phase3_config).run(split="train")
        Preprocessor(phase3_config).run(split="test")

        train_ds = MotionDataset.from_config(phase3_config, split="train")
        test_ds = MotionDataset.from_config(phase3_config, split="test")

        stats = compute_dataset_stats(
            train_ds, num_train=3, num_val=1, num_test=len(test_ds)
        )
        assert stats.num_samples == len(train_ds)
        assert stats.num_samples == len(synthetic_raw_dataset["kept_train_ids"])
        assert stats.num_test == len(synthetic_raw_dataset["kept_test_ids"])
        assert stats.min_motion_seq_length <= stats.avg_motion_seq_length <= stats.max_motion_seq_length
        assert stats.gloss_vocab_size > 0
        assert stats.token_value_range[0] <= stats.token_value_range[1]

    def test_empty_dataset_raises(self, phase3_config, tmp_path) -> None:
        # Point at a processed file that exists but is empty.
        empty_path = tmp_path / "empty.jsonl"
        empty_path.write_text("")
        empty_ds = MotionDataset(empty_path, phase3_config)
        with pytest.raises(StatisticsError):
            compute_dataset_stats(empty_ds, num_train=0, num_val=0, num_test=0)