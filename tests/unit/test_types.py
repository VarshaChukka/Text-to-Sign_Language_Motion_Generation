"""
tests/unit/test_types.py
-------------------------
Unit tests for the validation logic in src/types.py.

Covers:
  - MotionSample.__post_init__ structural invariants
  - MotionSample derived properties and the from_lists() constructor
  - InferenceRequest.__post_init__ validation
  - InferenceResult derived properties
  - DatasetStats.summary() smoke test
"""

from __future__ import annotations

import pytest

from src.constants import NUM_RVQ_LAYERS, TOKEN_VOCAB_SIZE
from src.types import (
    DatasetStats,
    InferenceRequest,
    InferenceResult,
    MotionSample,
)


# ===========================================================================
# Helpers
# ===========================================================================


def _make_sample(**overrides) -> MotionSample:
    """Build a valid MotionSample, overriding specific fields for negative tests."""
    defaults = dict(
        sentence="Hello there",
        gloss="HELLO THERE",
        base_tokens=(1, 2, 3),
        residual_tokens=tuple((10, 20, 30) for _ in range(NUM_RVQ_LAYERS - 1)),
        sample_id="row_0",
    )
    defaults.update(overrides)
    return MotionSample(**defaults)


# ===========================================================================
# MotionSample — construction / validation
# ===========================================================================


class TestMotionSampleValidation:
    def test_valid_sample_constructs(self) -> None:
        sample = _make_sample()
        assert sample.sentence == "Hello there"
        assert sample.sequence_length == 3

    def test_empty_sentence_raises(self) -> None:
        with pytest.raises(ValueError, match="sentence must not be empty"):
            _make_sample(sentence="")

    def test_whitespace_only_sentence_raises(self) -> None:
        with pytest.raises(ValueError, match="sentence must not be empty"):
            _make_sample(sentence="   ")

    def test_wrong_number_of_residual_layers_raises(self) -> None:
        with pytest.raises(ValueError, match="residual token layers"):
            _make_sample(residual_tokens=((1, 2, 3),))  # only 1, expected 5

    def test_residual_layer_length_mismatch_raises(self) -> None:
        bad_residuals = tuple((10, 20, 30) for _ in range(NUM_RVQ_LAYERS - 2)) + (
            (10, 20),  # wrong length: 2 instead of 3
        )
        with pytest.raises(ValueError, match="expected 3"):
            _make_sample(residual_tokens=bad_residuals)

    def test_negative_token_raises(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, "):
            _make_sample(base_tokens=(-1, 2, 3))

    def test_token_above_vocab_size_raises(self) -> None:
        too_large = TOKEN_VOCAB_SIZE  # one past the max valid value
        with pytest.raises(ValueError, match=r"\[0, "):
            _make_sample(base_tokens=(1, 2, too_large))

    def test_max_valid_token_value_accepted(self) -> None:
        max_token = TOKEN_VOCAB_SIZE - 1
        sample = _make_sample(base_tokens=(max_token, max_token, max_token))
        assert max_token in sample.base_tokens

    def test_invalid_values_reported_truncated_in_message(self) -> None:
        """Error message should truncate to at most 5 invalid values with '...'"""
        bad_tokens = tuple(TOKEN_VOCAB_SIZE + i for i in range(6))  # 6 invalid values
        matching_residuals = tuple((0, 0, 0, 0, 0, 0) for _ in range(NUM_RVQ_LAYERS - 1))
        with pytest.raises(ValueError, match=r"\.\.\."):
            _make_sample(base_tokens=bad_tokens, residual_tokens=matching_residuals)


# ===========================================================================
# MotionSample — properties and constructors
# ===========================================================================


class TestMotionSampleProperties:
    def test_sequence_length_matches_base_tokens(self) -> None:
        sample = _make_sample(
            base_tokens=(1, 2, 3, 4),
            residual_tokens=tuple((0, 0, 0, 0) for _ in range(NUM_RVQ_LAYERS - 1)),
        )
        assert sample.sequence_length == 4

    def test_all_token_layers_shape_and_order(self) -> None:
        sample = _make_sample()
        layers = sample.all_token_layers
        assert len(layers) == NUM_RVQ_LAYERS
        assert layers[0] == sample.base_tokens
        assert layers[1:] == sample.residual_tokens

    def test_is_frozen(self) -> None:
        sample = _make_sample()
        with pytest.raises(Exception):
            sample.sentence = "changed"  # type: ignore[misc]

    def test_from_lists_builds_equivalent_sample(self) -> None:
        residual_lists = [[10, 20, 30] for _ in range(NUM_RVQ_LAYERS - 1)]
        sample = MotionSample.from_lists(
            sentence="Hi",
            gloss="HI",
            base_tokens=[1, 2, 3],
            residual_tokens=residual_lists,
            sample_id="row_1",
        )
        assert sample.base_tokens == (1, 2, 3)
        assert sample.residual_tokens == tuple(tuple(layer) for layer in residual_lists)
        assert sample.sample_id == "row_1"

    def test_from_lists_propagates_validation(self) -> None:
        with pytest.raises(ValueError):
            MotionSample.from_lists(
                sentence="",  # invalid
                gloss="HI",
                base_tokens=[1, 2, 3],
                residual_tokens=[[1, 2, 3] for _ in range(NUM_RVQ_LAYERS - 1)],
            )

    def test_sample_id_defaults_to_none(self) -> None:
        sample = _make_sample(sample_id=None)
        assert sample.sample_id is None


# ===========================================================================
# InferenceRequest — validation
# ===========================================================================


class TestInferenceRequestValidation:
    def test_valid_request_constructs_with_defaults(self) -> None:
        req = InferenceRequest(text="Hello world")
        assert req.temperature == 1.0
        assert req.top_p == 0.9
        assert req.max_length is None

    def test_empty_text_raises(self) -> None:
        with pytest.raises(ValueError, match="text must not be empty"):
            InferenceRequest(text="")

    def test_whitespace_only_text_raises(self) -> None:
        with pytest.raises(ValueError, match="text must not be empty"):
            InferenceRequest(text="   ")

    @pytest.mark.parametrize("temperature", [0.0, -1.0, 2.1, 10.0])
    def test_temperature_out_of_range_raises(self, temperature: float) -> None:
        with pytest.raises(ValueError, match="temperature must be in"):
            InferenceRequest(text="Hello", temperature=temperature)

    @pytest.mark.parametrize("temperature", [0.01, 1.0, 2.0])
    def test_temperature_in_range_accepted(self, temperature: float) -> None:
        req = InferenceRequest(text="Hello", temperature=temperature)
        assert req.temperature == temperature

    @pytest.mark.parametrize("top_p", [0.0, -0.5, 1.1])
    def test_top_p_out_of_range_raises(self, top_p: float) -> None:
        with pytest.raises(ValueError, match="top_p must be in"):
            InferenceRequest(text="Hello", top_p=top_p)

    @pytest.mark.parametrize("max_length", [0, -1, -100])
    def test_non_positive_max_length_raises(self, max_length: int) -> None:
        with pytest.raises(ValueError, match="max_length must be a positive integer"):
            InferenceRequest(text="Hello", max_length=max_length)

    def test_positive_max_length_accepted(self) -> None:
        req = InferenceRequest(text="Hello", max_length=128)
        assert req.max_length == 128


# ===========================================================================
# InferenceResult — derived properties
# ===========================================================================


class TestInferenceResultProperties:
    def test_total_time_ms_sums_generation_and_reconstruction(self) -> None:
        result = InferenceResult(
            text="Hello",
            generated_tokens=((1, 2, 3),),
            generation_time_ms=100.0,
            reconstruction_time_ms=50.0,
        )
        assert result.total_time_ms == 150.0

    def test_num_frames_from_generated_tokens(self) -> None:
        result = InferenceResult(
            text="Hello",
            generated_tokens=((1, 2, 3, 4),),
        )
        assert result.num_frames == 4

    def test_num_frames_zero_when_no_tokens(self) -> None:
        result = InferenceResult(text="Hello", generated_tokens=())
        assert result.num_frames == 0

    def test_has_motion_false_by_default(self) -> None:
        result = InferenceResult(text="Hello", generated_tokens=((1, 2),))
        assert result.has_motion is False

    def test_has_motion_true_when_features_present(self) -> None:
        result = InferenceResult(
            text="Hello",
            generated_tokens=((1, 2),),
            motion_features=[[0.1, 0.2], [0.3, 0.4]],
        )
        assert result.has_motion is True


# ===========================================================================
# DatasetStats — smoke test
# ===========================================================================


class TestDatasetStatsSummary:
    def test_summary_contains_key_figures(self) -> None:
        stats = DatasetStats(
            num_samples=1000,
            num_train=850,
            num_val=100,
            num_test=50,
            avg_sentence_tokens=7.2,
            avg_motion_seq_length=108.0,
            max_motion_seq_length=1853,
            min_motion_seq_length=5,
            gloss_vocab_size=4211,
            token_value_range=(0, 511),
        )
        text = stats.summary()
        assert "1,000" in text
        assert "4,211" in text
        assert "(0, 511)" in text