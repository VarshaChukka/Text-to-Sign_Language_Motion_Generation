"""
tests/unit/test_dataset.py
-----------------------------
Unit tests for src/data/dataset.py.

Uses the ``synthetic_raw_dataset``/``phase3_config`` fixtures, running
the real Preprocessor first to produce genuine processed JSONL output,
then testing MotionDataset against that output (rather than hand-writing
JSONL, so these tests exercise the real integration boundary).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.data.dataset import (
    DatasetError,
    MotionDataset,
    MotionDatasetItem,
    load_motion_features_array,
)
from src.data.preprocessor import Preprocessor
from src.types import MotionSample


@pytest.fixture
def preprocessed(phase3_config):
    """Run the real preprocessor for both splits before dataset tests."""
    Preprocessor(phase3_config).run(split="train")
    Preprocessor(phase3_config).run(split="test")
    return phase3_config


class TestMotionDatasetConstruction:
    def test_from_config_train(self, preprocessed, synthetic_raw_dataset) -> None:
        ds = MotionDataset.from_config(preprocessed, split="train")
        assert len(ds) == len(synthetic_raw_dataset["kept_train_ids"])

    def test_from_config_test(self, preprocessed, synthetic_raw_dataset) -> None:
        ds = MotionDataset.from_config(preprocessed, split="test")
        assert len(ds) == len(synthetic_raw_dataset["kept_test_ids"])

    def test_invalid_split_raises(self, preprocessed) -> None:
        with pytest.raises(DatasetError):
            MotionDataset.from_config(preprocessed, split="validation")

    def test_missing_processed_file_raises(self, phase3_config) -> None:
        # Preprocessor never ran, so the processed file doesn't exist yet.
        with pytest.raises(DatasetError):
            MotionDataset.from_config(phase3_config, split="train")

    def test_direct_construction_from_path(self, preprocessed) -> None:
        ds = MotionDataset(preprocessed.data.processed_train_path, preprocessed)
        assert len(ds) > 0


class TestMotionDatasetItems:
    def test_train_item_has_motion_sample(self, preprocessed) -> None:
        ds = MotionDataset.from_config(preprocessed, split="train")
        item = ds[0]
        assert isinstance(item, MotionDatasetItem)
        assert item.has_tokens is True
        assert isinstance(item.motion_sample, MotionSample)

    def test_test_item_has_no_motion_sample(self, preprocessed) -> None:
        ds = MotionDataset.from_config(preprocessed, split="test")
        item = ds[0]
        assert item.has_tokens is False
        assert item.motion_sample is None

    def test_sample_id_matches_expected(self, preprocessed, synthetic_raw_dataset) -> None:
        ds = MotionDataset.from_config(preprocessed, split="train")
        ids = {ds[i].sample_id for i in range(len(ds))}
        assert ids == set(synthetic_raw_dataset["kept_train_ids"])

    def test_auxiliary_files_not_resolved_by_default(self, preprocessed) -> None:
        ds = MotionDataset.from_config(preprocessed, split="train", resolve_auxiliary_files=False)
        item = ds[0]
        assert item.bvh_path is None
        assert item.motion_features_path is None
        assert item.bvh_available is False
        assert item.motion_features_available is False

    def test_auxiliary_files_resolved_when_requested(self, preprocessed) -> None:
        ds = MotionDataset.from_config(preprocessed, split="train", resolve_auxiliary_files=True)
        item = ds[0]
        assert item.bvh_path is not None
        assert item.motion_features_path is not None
        # These fixture samples have real .npy/.bvh files written for kept ids.
        assert item.motion_features_available is True
        assert item.bvh_available is True

    def test_has_tokens_property_on_dataset(self, preprocessed) -> None:
        train_ds = MotionDataset.from_config(preprocessed, split="train")
        test_ds = MotionDataset.from_config(preprocessed, split="test")
        assert train_ds.has_tokens is True
        assert test_ds.has_tokens is False

    def test_len_matches_record_count(self, preprocessed) -> None:
        ds = MotionDataset.from_config(preprocessed, split="train")
        with open(preprocessed.data.processed_train_path) as f:
            n_records = sum(1 for _ in f)
        assert len(ds) == n_records


class TestLoadMotionFeaturesArray:
    def test_loads_valid_npy(self, tmp_path) -> None:
        path = tmp_path / "sample.npy"
        arr = np.zeros((5, 668), dtype="float32")
        np.save(path, arr)
        loaded = load_motion_features_array(path)
        assert loaded.shape == (5, 668)

    def test_missing_file_raises(self, tmp_path) -> None:
        with pytest.raises(DatasetError):
            load_motion_features_array(tmp_path / "does_not_exist.npy")

    def test_corrupted_file_raises(self, tmp_path) -> None:
        path = tmp_path / "corrupt.npy"
        path.write_bytes(b"not a valid npy file")
        with pytest.raises(DatasetError):
            load_motion_features_array(path)

    def test_end_to_end_from_dataset_item(self, preprocessed) -> None:
        ds = MotionDataset.from_config(preprocessed, split="train", resolve_auxiliary_files=True)
        item = ds[0]
        arr = load_motion_features_array(item.motion_features_path)
        assert arr.shape == (3, 668)  # synthetic fixture writes seq_len=3 features