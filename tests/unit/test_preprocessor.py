"""
tests/unit/test_preprocessor.py
---------------------------------
Unit tests for src/data/preprocessor.py.

Uses the ``synthetic_raw_dataset`` / ``phase3_config`` fixtures (see
tests/conftest.py) instead of the real Motion-S dataset, which is not
present in this environment. Every fixture row's expected outcome is
documented explicitly so these tests assert on exact behavior rather
than vague "some rows dropped" checks.
"""

from __future__ import annotations

import json

import pytest

from src.data.preprocessor import (
    Preprocessor,
    PreprocessingError,
    TextOnlyRecord,
    process_row,
    process_text_only_row,
)
from src.types import MotionSample


# ===========================================================================
# process_row (single-row unit, no filesystem)
# ===========================================================================


class TestProcessRow:
    def _valid_row(self, **overrides) -> dict:
        row = {
            "sentence": "Hello there",
            "gloss": "HELLO THERE",
            "base_tokens": "[1, 2, 3]",
            "residual_1": "[1, 2, 3]",
            "residual_2": "[1, 2, 3]",
            "residual_3": "[1, 2, 3]",
            "residual_4": "[1, 2, 3]",
            "residual_5": "[1, 2, 3]",
        }
        row.update(overrides)
        return row

    def test_valid_row_kept(self) -> None:
        result = process_row(self._valid_row(), sample_id="s1", motion_features_dir=None)
        assert result.kept is True
        assert isinstance(result.sample, MotionSample)
        assert result.sample.sample_id == "s1"

    def test_malformed_json_token_dropped(self) -> None:
        result = process_row(
            self._valid_row(base_tokens="not-a-list"), sample_id="s2", motion_features_dir=None
        )
        assert result.kept is False
        assert result.dropped_reason is not None

    def test_empty_sentence_dropped(self) -> None:
        result = process_row(self._valid_row(sentence=""), sample_id="s3", motion_features_dir=None)
        assert result.kept is False

    def test_missing_motion_features_file_dropped(self, tmp_path) -> None:
        # motion_features_dir given, but no matching .npy file exists
        result = process_row(
            self._valid_row(), sample_id="missing123", motion_features_dir=tmp_path
        )
        assert result.kept is False
        assert "missing" in (result.dropped_reason or "").lower() or "file" in (
            result.dropped_reason or ""
        ).lower()

    def test_present_motion_features_file_kept(self, tmp_path) -> None:
        (tmp_path / "present123.npy").write_bytes(b"fake")
        result = process_row(
            self._valid_row(), sample_id="present123", motion_features_dir=tmp_path
        )
        assert result.kept is True

    def test_none_motion_features_dir_skips_file_check(self) -> None:
        # When motion_features_dir is None, the dynamic missing-file check
        # is skipped entirely (e.g. Motion-Features/ directory absent).
        result = process_row(
            self._valid_row(), sample_id="anything", motion_features_dir=None
        )
        assert result.kept is True


# ===========================================================================
# process_text_only_row
# ===========================================================================


class TestProcessTextOnlyRow:
    def test_valid_row_kept(self) -> None:
        record, issues = process_text_only_row(
            {"sentence": "Hello", "gloss": "HI"}, sample_id="t1"
        )
        assert issues == []
        assert isinstance(record, TextOnlyRecord)
        assert record.sentence == "Hello"
        assert record.sample_id == "t1"

    def test_missing_gloss_column_defaults_to_empty(self) -> None:
        record, issues = process_text_only_row({"sentence": "Hello"}, sample_id="t2")
        assert issues == []
        assert record.gloss == ""

    def test_empty_sentence_dropped(self) -> None:
        record, issues = process_text_only_row({"sentence": "", "gloss": "X"}, sample_id="t3")
        assert record is None
        assert len(issues) == 1

    def test_missing_sentence_column_dropped(self) -> None:
        record, issues = process_text_only_row({"gloss": "X"}, sample_id="t4")
        assert record is None
        assert issues[0].code == "missing_column"


# ===========================================================================
# Preprocessor.run — full pipeline against the synthetic raw dataset
# ===========================================================================


class TestPreprocessorRunTrain:
    def test_kept_ids_match_expected(self, phase3_config, synthetic_raw_dataset) -> None:
        manifest = Preprocessor(phase3_config).run(split="train")
        expected_kept = set(synthetic_raw_dataset["kept_train_ids"])

        with open(phase3_config.data.processed_train_path) as f:
            kept_ids = {json.loads(line)["sample_id"] for line in f}

        assert kept_ids == expected_kept
        assert manifest.num_kept == len(expected_kept)

    def test_missing_motion_features_dropped_dynamically(
        self, phase3_config, synthetic_raw_dataset
    ) -> None:
        manifest = Preprocessor(phase3_config).run(split="train")
        missing_ids = set(synthetic_raw_dataset["missing_feature_ids"])
        dropped_for_missing_file = set()
        for reason, ids in manifest.dropped_ids_by_reason.items():
            if "missing" in reason.lower() or "file" in reason.lower():
                dropped_for_missing_file.update(ids)
        assert missing_ids.issubset(dropped_for_missing_file)

    def test_malformed_token_row_dropped(self, phase3_config, synthetic_raw_dataset) -> None:
        manifest = Preprocessor(phase3_config).run(split="train")
        all_dropped_ids = {i for ids in manifest.dropped_ids_by_reason.values() for i in ids}
        assert synthetic_raw_dataset["malformed_token_id"] in all_dropped_ids

    def test_empty_sentence_row_dropped(self, phase3_config, synthetic_raw_dataset) -> None:
        manifest = Preprocessor(phase3_config).run(split="train")
        all_dropped_ids = {i for ids in manifest.dropped_ids_by_reason.values() for i in ids}
        assert synthetic_raw_dataset["empty_sentence_id"] in all_dropped_ids

    def test_manifest_counts_are_internally_consistent(
        self, phase3_config, synthetic_raw_dataset
    ) -> None:
        manifest = Preprocessor(phase3_config).run(split="train")
        assert manifest.num_kept + manifest.num_dropped == manifest.num_raw_rows
        assert sum(manifest.dropped_reasons.values()) == manifest.num_dropped

    def test_id_column_auto_detected(self, phase3_config) -> None:
        manifest = Preprocessor(phase3_config).run(split="train")
        assert manifest.id_column == "id"

    def test_raw_dataset_untouched(self, phase3_config, synthetic_raw_dataset) -> None:
        raw_dir = synthetic_raw_dataset["raw_dir"]
        train_csv = raw_dir / "train.csv"
        before = train_csv.read_bytes()
        before_files = sorted(p.name for p in raw_dir.rglob("*") if p.is_file())

        Preprocessor(phase3_config).run(split="train")

        after = train_csv.read_bytes()
        after_files = sorted(p.name for p in raw_dir.rglob("*") if p.is_file())
        assert before == after
        assert before_files == after_files

    def test_metadata_file_written(self, phase3_config) -> None:
        Preprocessor(phase3_config).run(split="train")
        assert phase3_config.data.processed_metadata_path.exists()
        metadata = json.loads(phase3_config.data.processed_metadata_path.read_text())
        assert "train" in metadata

    def test_missing_raw_csv_raises(self, phase3_config) -> None:
        phase3_config.data.raw_dir_path  # sanity: exists
        bad_config = phase3_config.model_copy(deep=True)
        bad_config.data.train_filename = "does_not_exist.csv"
        with pytest.raises(PreprocessingError):
            Preprocessor(bad_config).run(split="train")

    def test_invalid_split_raises(self, phase3_config) -> None:
        with pytest.raises(PreprocessingError):
            Preprocessor(phase3_config).run(split="validation")


class TestPreprocessorRunTest:
    def test_kept_ids_match_expected(self, phase3_config, synthetic_raw_dataset) -> None:
        manifest = Preprocessor(phase3_config).run(split="test")
        expected_kept = set(synthetic_raw_dataset["kept_test_ids"])

        with open(phase3_config.data.processed_test_path) as f:
            kept_ids = {json.loads(line)["sample_id"] for line in f}

        assert kept_ids == expected_kept
        assert manifest.num_kept == len(expected_kept)

    def test_records_have_no_tokens(self, phase3_config) -> None:
        Preprocessor(phase3_config).run(split="test")
        with open(phase3_config.data.processed_test_path) as f:
            records = [json.loads(line) for line in f]
        assert all(r["base_tokens"] is None for r in records)

    def test_empty_sentence_dropped(self, phase3_config, synthetic_raw_dataset) -> None:
        manifest = Preprocessor(phase3_config).run(split="test")
        all_dropped_ids = {i for ids in manifest.dropped_ids_by_reason.values() for i in ids}
        assert synthetic_raw_dataset["dropped_test_id"] in all_dropped_ids

    def test_train_and_test_manifests_coexist_in_metadata(self, phase3_config) -> None:
        Preprocessor(phase3_config).run(split="train")
        Preprocessor(phase3_config).run(split="test")
        metadata = json.loads(phase3_config.data.processed_metadata_path.read_text())
        assert "train" in metadata and "test" in metadata