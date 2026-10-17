"""
tests/unit/test_dataloader.py
--------------------------------
Unit tests for src/data/dataloader.py.

Runs the real Preprocessor against the synthetic raw dataset fixture,
then exercises the DataLoader factories and train/val split utility
against genuine processed output.
"""

from __future__ import annotations

import pytest

from src.data.collate import MotionBatch, TextOnlyBatch
from src.data.dataloader import (
    DataLoaderError,
    build_test_dataloader,
    build_train_dataloader,
    build_val_dataloader,
    split_train_val,
)
from src.data.dataset import MotionDataset
from src.data.preprocessor import Preprocessor


@pytest.fixture
def preprocessed(phase3_config):
    Preprocessor(phase3_config).run(split="train")
    Preprocessor(phase3_config).run(split="test")
    return phase3_config


class TestSplitTrainVal:
    def test_split_sizes_match_config_ratios(self, preprocessed) -> None:
        full_ds = MotionDataset.from_config(preprocessed, split="train")
        train_subset, val_subset = split_train_val(full_ds, preprocessed)
        assert len(train_subset) + len(val_subset) == len(full_ds)
        # phase3_config fixture uses train_split=0.75, val_split=0.25
        expected_val_size = round(len(full_ds) * 0.25)
        assert abs(len(val_subset) - expected_val_size) <= 1

    def test_split_is_reproducible_given_same_seed(self, preprocessed) -> None:
        full_ds = MotionDataset.from_config(preprocessed, split="train")
        train_1, val_1 = split_train_val(full_ds, preprocessed)
        train_2, val_2 = split_train_val(full_ds, preprocessed)
        assert list(train_1.indices) == list(train_2.indices)
        assert list(val_1.indices) == list(val_2.indices)

    def test_split_produces_disjoint_indices(self, preprocessed) -> None:
        full_ds = MotionDataset.from_config(preprocessed, split="train")
        train_subset, val_subset = split_train_val(full_ds, preprocessed)
        assert set(train_subset.indices).isdisjoint(set(val_subset.indices))

    def test_token_less_dataset_raises(self, preprocessed) -> None:
        test_ds = MotionDataset.from_config(preprocessed, split="test")
        with pytest.raises(DataLoaderError):
            split_train_val(test_ds, preprocessed)


class TestBuildTrainDataloader:
    def test_yields_motion_batches(self, preprocessed) -> None:
        loader = build_train_dataloader(preprocessed)
        batches = list(loader)
        assert len(batches) > 0
        assert all(isinstance(b, MotionBatch) for b in batches)

    def test_uses_configured_batch_size(self, preprocessed) -> None:
        loader = build_train_dataloader(preprocessed)
        first_batch = next(iter(loader))
        assert len(first_batch) <= preprocessed.training.batch_size

    def test_accepts_explicit_subset(self, preprocessed) -> None:
        full_ds = MotionDataset.from_config(preprocessed, split="train")
        train_subset, _ = split_train_val(full_ds, preprocessed)
        loader = build_train_dataloader(preprocessed, dataset=train_subset)
        batches = list(loader)
        # drop_last=True for the train loader: every batch must be full-sized.
        assert all(len(b) == preprocessed.training.batch_size for b in batches)


class TestBuildValDataloader:
    def test_keeps_last_partial_batch(self, preprocessed) -> None:
        full_ds = MotionDataset.from_config(preprocessed, split="train")
        _, val_subset = split_train_val(full_ds, preprocessed)
        loader = build_val_dataloader(preprocessed, dataset=val_subset)
        total_items = sum(len(b) for b in loader)
        assert total_items == len(val_subset)


class TestBuildTestDataloader:
    def test_yields_text_only_batches(self, preprocessed) -> None:
        loader = build_test_dataloader(preprocessed)
        batches = list(loader)
        assert len(batches) > 0
        assert all(isinstance(b, TextOnlyBatch) for b in batches)

    def test_covers_all_test_samples(self, preprocessed, synthetic_raw_dataset) -> None:
        loader = build_test_dataloader(preprocessed)
        total_items = sum(len(b) for b in loader)
        assert total_items == len(synthetic_raw_dataset["kept_test_ids"])