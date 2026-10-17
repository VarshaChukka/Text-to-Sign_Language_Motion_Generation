"""
tests/unit/test_validators.py
-------------------------------
Unit tests for src/data/validators.py.

Covers every public validator function plus the ValidationResult/
ValidationIssue result types, using synthetic inputs (no real dataset
files needed for this module — it operates on already-in-memory values).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.constants import DATASET_REQUIRED_COLS, NUM_RVQ_LAYERS, TOKEN_VOCAB_SIZE
from src.data.validators import (
    ValidationIssue,
    ValidationResult,
    validate_file_exists,
    validate_non_empty_sequence,
    validate_non_empty_text,
    validate_required_columns,
    validate_row,
    validate_sequence_lengths,
    validate_token_range,
)


# ===========================================================================
# ValidationIssue / ValidationResult
# ===========================================================================


class TestValidationResultTypes:
    def test_ok_result_is_valid_with_no_issues(self) -> None:
        result = ValidationResult.ok()
        assert result.is_valid is True
        assert result.issues == []

    def test_failed_with_issues_is_invalid(self) -> None:
        issue = ValidationIssue(code="x", message="bad")
        result = ValidationResult.failed([issue])
        assert result.is_valid is False
        assert result.issues == [issue]

    def test_failed_with_no_issues_is_valid(self) -> None:
        result = ValidationResult.failed([])
        assert result.is_valid is True

    def test_merged_with_combines_issues(self) -> None:
        a = ValidationResult.failed([ValidationIssue(code="a", message="a")])
        b = ValidationResult.failed([ValidationIssue(code="b", message="b")])
        merged = a.merged_with(b)
        assert merged.is_valid is False
        assert len(merged.issues) == 2

    def test_issue_str_includes_sample_id(self) -> None:
        issue = ValidationIssue(code="bad_thing", message="oops", sample_id="42")
        assert "[42]" in str(issue)
        assert "bad_thing" in str(issue)

    def test_issue_str_without_sample_id(self) -> None:
        issue = ValidationIssue(code="bad_thing", message="oops")
        assert str(issue) == "bad_thing: oops"


# ===========================================================================
# validate_required_columns
# ===========================================================================


class TestValidateRequiredColumns:
    def test_all_present_returns_no_issues(self) -> None:
        issues = validate_required_columns(DATASET_REQUIRED_COLS, DATASET_REQUIRED_COLS)
        assert issues == []

    def test_missing_column_reported(self) -> None:
        columns = [c for c in DATASET_REQUIRED_COLS if c != "sentence"]
        issues = validate_required_columns(columns, DATASET_REQUIRED_COLS)
        assert len(issues) == 1
        assert issues[0].code == "missing_column"
        assert "sentence" in issues[0].message

    def test_multiple_missing_columns_each_reported(self) -> None:
        issues = validate_required_columns([], required=["a", "b", "c"])
        assert len(issues) == 3


# ===========================================================================
# validate_token_range
# ===========================================================================


class TestValidateTokenRange:
    def test_all_valid_tokens_returns_no_issues(self) -> None:
        issues = validate_token_range([0, 1, TOKEN_VOCAB_SIZE - 1])
        assert issues == []

    def test_negative_token_flagged(self) -> None:
        issues = validate_token_range([-1, 0, 1])
        assert len(issues) == 1
        assert issues[0].code == "token_out_of_range"

    def test_token_above_vocab_size_flagged(self) -> None:
        issues = validate_token_range([TOKEN_VOCAB_SIZE])
        assert len(issues) == 1
        assert issues[0].code == "token_out_of_range"

    def test_custom_vocab_size_respected(self) -> None:
        assert validate_token_range([9], vocab_size=10) == []
        issues = validate_token_range([10], vocab_size=10)
        assert len(issues) == 1

    def test_sample_id_propagated_to_issue(self) -> None:
        issues = validate_token_range([-1], sample_id="row-7")
        assert issues[0].sample_id == "row-7"

    def test_message_truncates_long_invalid_list(self) -> None:
        invalid = list(range(TOKEN_VOCAB_SIZE, TOKEN_VOCAB_SIZE + 10))
        issues = validate_token_range(invalid)
        assert "..." in issues[0].message


# ===========================================================================
# validate_sequence_lengths
# ===========================================================================


class TestValidateSequenceLengths:
    def test_consistent_lengths_returns_no_issues(self) -> None:
        base = [1, 2, 3]
        residuals = [[1, 2, 3] for _ in range(NUM_RVQ_LAYERS - 1)]
        assert validate_sequence_lengths(base, residuals) == []

    def test_wrong_number_of_residual_layers_flagged(self) -> None:
        base = [1, 2, 3]
        residuals = [[1, 2, 3]]  # only 1, expected NUM_RVQ_LAYERS - 1
        issues = validate_sequence_lengths(base, residuals)
        assert any(i.code == "wrong_residual_layer_count" for i in issues)

    def test_mismatched_layer_length_flagged(self) -> None:
        base = [1, 2, 3]
        residuals = [[1, 2, 3] for _ in range(NUM_RVQ_LAYERS - 2)] + [[1, 2]]
        issues = validate_sequence_lengths(base, residuals)
        assert any(i.code == "sequence_length_mismatch" for i in issues)

    def test_sample_id_propagated(self) -> None:
        issues = validate_sequence_lengths([1], [[1, 2]], sample_id="s1")
        assert issues[0].sample_id == "s1"


# ===========================================================================
# validate_non_empty_sequence / validate_non_empty_text
# ===========================================================================


class TestNonEmptyValidators:
    def test_non_empty_sequence_passes(self) -> None:
        assert validate_non_empty_sequence([1, 2, 3]) == []

    def test_empty_sequence_flagged(self) -> None:
        issues = validate_non_empty_sequence([])
        assert len(issues) == 1
        assert issues[0].code == "empty_sequence"

    def test_non_empty_text_passes(self) -> None:
        assert validate_non_empty_text("hello", "sentence") == []

    @pytest.mark.parametrize("text", ["", "   ", "\t\n"])
    def test_empty_or_whitespace_text_flagged(self, text: str) -> None:
        issues = validate_non_empty_text(text, "sentence")
        assert len(issues) == 1
        assert issues[0].code == "empty_text_field"
        assert "sentence" in issues[0].message


# ===========================================================================
# validate_file_exists
# ===========================================================================


class TestValidateFileExists:
    def test_existing_file_passes(self, tmp_path: Path) -> None:
        f = tmp_path / "sample.npy"
        f.write_bytes(b"data")
        assert validate_file_exists(f) == []

    def test_missing_file_flagged(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.npy"
        issues = validate_file_exists(missing, sample_id="s1", description="Motion-Features file")
        assert len(issues) == 1
        assert issues[0].code == "missing_file"
        assert issues[0].sample_id == "s1"
        assert "Motion-Features file" in issues[0].message


# ===========================================================================
# validate_row (aggregate)
# ===========================================================================


def _valid_parsed_row(**overrides) -> dict:
    row = {
        "sentence": "Hello there",
        "gloss": "HELLO THERE",
        "base_tokens": [1, 2, 3],
        "residual_1": [1, 2, 3],
        "residual_2": [1, 2, 3],
        "residual_3": [1, 2, 3],
        "residual_4": [1, 2, 3],
        "residual_5": [1, 2, 3],
    }
    row.update(overrides)
    return row


class TestValidateRow:
    def test_valid_row_passes(self) -> None:
        result = validate_row(_valid_parsed_row())
        assert result.is_valid is True
        assert result.issues == []

    def test_missing_column_short_circuits_other_checks(self) -> None:
        row = _valid_parsed_row()
        del row["gloss"]
        result = validate_row(row)
        assert result.is_valid is False
        assert any(i.code == "missing_column" for i in result.issues)

    def test_empty_sentence_flagged(self) -> None:
        result = validate_row(_valid_parsed_row(sentence=""))
        assert result.is_valid is False
        assert any(i.code == "empty_text_field" for i in result.issues)

    def test_out_of_range_token_flagged(self) -> None:
        result = validate_row(_valid_parsed_row(base_tokens=[-1, 2, 3]))
        assert result.is_valid is False
        assert any(i.code == "token_out_of_range" for i in result.issues)

    def test_mismatched_sequence_lengths_flagged(self) -> None:
        result = validate_row(_valid_parsed_row(residual_1=[1, 2]))
        assert result.is_valid is False
        assert any(i.code == "sequence_length_mismatch" for i in result.issues)

    def test_sample_id_propagated_through_aggregate(self) -> None:
        result = validate_row(_valid_parsed_row(sentence=""), sample_id="row-99")
        assert result.issues[0].sample_id == "row-99"

    def test_custom_vocab_size_respected(self) -> None:
        result = validate_row(_valid_parsed_row(base_tokens=[9]), vocab_size=10)
        # length mismatch (base has 1, residuals have 3) will still fire,
        # but token range itself should pass with vocab_size=10
        assert not any(i.code == "token_out_of_range" for i in result.issues)