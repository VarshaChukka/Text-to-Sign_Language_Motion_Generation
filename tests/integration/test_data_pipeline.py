"""
tests/integration/test_data_pipeline.py
------------------------------------------
Integration tests for the complete Phase 3 data pipeline:

    raw CSV --> Preprocessor --> processed JSONL --> MotionDataset
    --> split_train_val --> DataLoader --> collate --> DatasetStats

Unlike the unit tests (which test each module against small, targeted
inputs), this module runs the entire pipeline once, end-to-end, against
the synthetic raw dataset fixture and checks the invariants that matter
across module boundaries: nothing in ``data/raw`` is touched, every
downstream stage sees the exact set of samples the preprocessor decided
to keep, and batches produced at the end are well-formed tensors.

NOTE ON REAL DATA: the real Motion-S dataset (``data/raw/``) is not
present in this environment — see docs/project_report.md. These tests
therefore validate pipeline *behavior* against a synthetic dataset that
mirrors the real schema; they do not (and cannot, here) validate against
the actual ~15k-row Motion-S CSV. Running this same test file against
a real ``data/raw/`` directory (by pointing ``ConfigLoader`` at it) is
the recommended remaining validation step once the dataset is available
locally.
"""

from __future__ import annotations

import json

import torch

from src.data.collate import MotionBatch, TextOnlyBatch
from src.data.dataloader import build_test_dataloader, build_train_dataloader, build_val_dataloader, split_train_val
from src.data.dataset import MotionDataset, load_motion_features_array
from src.data.preprocessor import Preprocessor
from src.data.statistics import compute_dataset_stats


class TestFullDataPipeline:
    def test_end_to_end_pipeline(self, phase3_config, synthetic_raw_dataset) -> None:
        raw_dir = synthetic_raw_dataset["raw_dir"]
        train_csv_before = (raw_dir / "train.csv").read_bytes()
        test_csv_before = (raw_dir / "test.csv").read_bytes()
        raw_files_before = sorted(p.name for p in raw_dir.rglob("*") if p.is_file())

        # 1. Preprocess both splits.
        train_manifest = Preprocessor(phase3_config).run(split="train")
        test_manifest = Preprocessor(phase3_config).run(split="test")

        assert train_manifest.num_kept == len(synthetic_raw_dataset["kept_train_ids"])
        assert test_manifest.num_kept == len(synthetic_raw_dataset["kept_test_ids"])

        # 2. Raw dataset must remain byte-for-byte unchanged.
        assert (raw_dir / "train.csv").read_bytes() == train_csv_before
        assert (raw_dir / "test.csv").read_bytes() == test_csv_before
        raw_files_after = sorted(p.name for p in raw_dir.rglob("*") if p.is_file())
        assert raw_files_after == raw_files_before

        # 3. Processed output only exists under processed_dir.
        assert phase3_config.data.processed_train_path.exists()
        assert phase3_config.data.processed_test_path.exists()
        assert phase3_config.data.processed_metadata_path.exists()

        # 4. Load via MotionDataset; every kept sample should be reconstructible.
        train_ds = MotionDataset.from_config(
            phase3_config, split="train", resolve_auxiliary_files=True
        )
        test_ds = MotionDataset.from_config(phase3_config, split="test")

        assert len(train_ds) == train_manifest.num_kept
        assert len(test_ds) == test_manifest.num_kept

        for i in range(len(train_ds)):
            item = train_ds[i]
            assert item.has_tokens
            assert item.motion_features_available  # kept ids all have real .npy in the fixture
            arr = load_motion_features_array(item.motion_features_path)
            assert arr.shape[1] == 668  # SMPL-X feature dim

        for i in range(len(test_ds)):
            item = test_ds[i]
            assert not item.has_tokens
            assert item.sentence  # non-empty by construction (dropped otherwise)

        # 5. Train/val split, disjoint and reproducible.
        train_subset, val_subset = split_train_val(train_ds, phase3_config)
        assert len(train_subset) + len(val_subset) == len(train_ds)
        assert set(train_subset.indices).isdisjoint(set(val_subset.indices))

        # 6. DataLoaders produce well-formed batches.
        train_loader = build_train_dataloader(phase3_config, dataset=train_subset)
        val_loader = build_val_dataloader(phase3_config, dataset=val_subset)
        test_loader = build_test_dataloader(phase3_config)

        val_batches = list(val_loader)
        assert all(isinstance(b, MotionBatch) for b in val_batches)
        assert sum(len(b) for b in val_batches) == len(val_subset)
        for b in val_batches:
            assert b.tokens.dtype == torch.long
            assert b.attention_mask.dtype == torch.bool
            assert b.tokens.shape[0] == b.attention_mask.shape[0] == len(b)
            assert b.tokens.shape[1] == 6  # NUM_RVQ_LAYERS
            assert b.tokens.shape[2] == b.attention_mask.shape[1]

        test_batches = list(test_loader)
        assert all(isinstance(b, TextOnlyBatch) for b in test_batches)
        assert sum(len(b) for b in test_batches) == len(test_ds)

        # 7. Statistics are computable and internally consistent.
        stats = compute_dataset_stats(
            train_ds, num_train=len(train_subset), num_val=len(val_subset), num_test=len(test_ds)
        )
        assert stats.num_train + stats.num_val == stats.num_samples
        assert stats.min_motion_seq_length <= stats.max_motion_seq_length

        # 8. Metadata JSON captures both splits with matching drop counts.
        metadata = json.loads(phase3_config.data.processed_metadata_path.read_text())
        assert metadata["train"]["num_kept"] == train_manifest.num_kept
        assert metadata["test"]["num_kept"] == test_manifest.num_kept
        assert (
            synthetic_raw_dataset["malformed_token_id"]
            in [i for ids in metadata["train"]["dropped_ids_by_reason"].values() for i in ids]
        )
        assert (
            synthetic_raw_dataset["empty_sentence_id"]
            in [i for ids in metadata["train"]["dropped_ids_by_reason"].values() for i in ids]
        )
        for missing_id in synthetic_raw_dataset["missing_feature_ids"]:
            assert missing_id in [
                i for ids in metadata["train"]["dropped_ids_by_reason"].values() for i in ids
            ]

    def test_rerunning_preprocessing_is_idempotent(self, phase3_config) -> None:
        """Running the preprocessor twice should produce identical output,
        not append/duplicate records."""
        manifest_1 = Preprocessor(phase3_config).run(split="train")
        with open(phase3_config.data.processed_train_path) as f:
            records_1 = [json.loads(line) for line in f]

        manifest_2 = Preprocessor(phase3_config).run(split="train")
        with open(phase3_config.data.processed_train_path) as f:
            records_2 = [json.loads(line) for line in f]

        assert manifest_1.num_kept == manifest_2.num_kept
        assert records_1 == records_2