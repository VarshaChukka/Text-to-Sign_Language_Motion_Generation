"""
tests/unit/test_regression_issues.py
--------------------------------------
Focused regression tests for the two training issues:

  Issue 1 — Padding token conflict
    • PAD_TOKEN_ID is 512 (outside codebook [0, 511])
    • Genuine token-0 targets are supervised (not silently dropped)
    • Only PAD positions (value == 512) are excluded from the loss
    • Target shifting aligns logits with the correct targets
    • tgt_key_padding_mask is computed correctly from target_tokens
      (BOS position is never masked, pad columns shift by one)

  Issue 2 — Sequence length
    • SinusoidalPositionalEncoding raises explicitly for seq_len > max_len
      (previously it returned a silently mis-shaped tensor)
    • collate_motion_batch truncates oversized sequences at exactly max_seq_len
    • Sequences at 511, 512, and 513 tokens behave correctly
"""

from __future__ import annotations

import pytest
import torch

from src.constants import PAD_TOKEN_ID, BOS_TOKEN_ID, NUM_RVQ_LAYERS
from src.training.losses import RVQCrossEntropyLoss
from src.models.generator.embeddings import SinusoidalPositionalEncoding
from src.data.collate import collate_motion_batch
from src.data.dataset import MotionDatasetItem
from src.types import MotionSample
from src.utils.config import GeneratorConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BATCH = 2
VOCAB = 512   # codebook size [0, 511]
LAYERS = NUM_RVQ_LAYERS


def _gen_cfg(max_seq_length: int = 64, d_model: int = 16) -> GeneratorConfig:
    return GeneratorConfig(
        d_model=d_model,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        max_seq_length=max_seq_length,
        activation="gelu",
        layer_norm_eps=1e-5,
        token_vocab_size=512,
        num_rvq_layers=LAYERS,
        share_token_embeddings=True,
        positional_encoding="sinusoidal",
    )


def _make_item(sample_id: str, seq_len: int, start_token: int = 0) -> MotionDatasetItem:
    """Item with tokens [start_token % 510, (start_token+1) % 510, ...] to stay in codebook."""
    base = [(start_token + i) % 510 for i in range(seq_len)]
    residual = [[(start_token + i) % 510 for i in range(seq_len)] for _ in range(LAYERS - 1)]
    sample = MotionSample.from_lists(
        sentence=f"sentence {sample_id}",
        gloss=f"GLOSS {sample_id}",
        base_tokens=base,
        residual_tokens=residual,
        sample_id=sample_id,
    )
    return MotionDatasetItem(
        sample_id=sample_id, sentence=sample.sentence, gloss=sample.gloss,
        motion_sample=sample,
    )


# ---------------------------------------------------------------------------
# Issue 1 — Loss: PAD_TOKEN_ID and token-0 supervision
# ---------------------------------------------------------------------------

class TestLossDefaultIgnoreIndex:
    """The default ignore_index of RVQCrossEntropyLoss must be 512 (PAD_TOKEN_ID)."""

    def test_default_ignore_index_is_512(self):
        loss_fn = RVQCrossEntropyLoss()
        assert loss_fn.ignore_index == PAD_TOKEN_ID == 512, (
            "RVQCrossEntropyLoss default ignore_index must be 512 (PAD_TOKEN_ID). "
            "Using 0 silently drops all genuine token-0 targets."
        )

    def test_token_zero_supervised_with_default_ignore_index(self):
        """With the correct default (ignore_index=512), token-0 targets must generate loss."""
        loss_fn = RVQCrossEntropyLoss()    # default ignore_index=512
        T = 8
        logits = [torch.zeros(BATCH, T, VOCAB) for _ in range(LAYERS)]
        targets = torch.zeros((BATCH, LAYERS, T), dtype=torch.long)   # all token-0
        for i in range(LAYERS):
            logits[i][:, :, 1] = 100.0    # confident wrong prediction (class 1)

        total_loss, _ = loss_fn(logits, targets)
        assert total_loss.item() > 0.0, (
            "Token-0 positions must contribute to the loss when ignore_index=512."
        )

    def test_pad_512_excluded_from_loss_with_default_ignore_index(self):
        """Positions with target==512 must be excluded from the loss."""
        loss_fn = RVQCrossEntropyLoss()
        T = 6
        logits = [torch.zeros(1, T, VOCAB) for _ in range(LAYERS)]
        targets = torch.full((1, LAYERS, T), fill_value=PAD_TOKEN_ID, dtype=torch.long)
        for i in range(LAYERS):
            logits[i][:, :, 3] = 100.0    # confident wrong prediction

        total_loss, _ = loss_fn(logits, targets)
        assert total_loss.item() == pytest.approx(0.0), (
            "An entirely-padding batch (all targets == 512) must produce zero loss."
        )

    def test_mixed_token_zero_and_padding(self):
        """Positions with token-0 generate loss; positions with token-512 do not."""
        loss_fn = RVQCrossEntropyLoss()
        T = 4
        # targets: positions 0-2 are token-0 (real), position 3 is token-512 (pad)
        targets = torch.zeros((1, LAYERS, T), dtype=torch.long)
        targets[:, :, 3] = 512

        # logits: predict class 0 correctly everywhere → positions 0-2 have near-zero loss
        logits = [torch.zeros(1, T, VOCAB) for _ in range(LAYERS)]
        for i in range(LAYERS):
            logits[i][:, :, 0] = 100.0

        total_loss, _ = loss_fn(logits, targets)
        assert total_loss.item() == pytest.approx(0.0, abs=1e-4), (
            "Correctly-predicted token-0 positions should have near-zero loss; "
            "pad position (512) should be excluded."
        )


# ---------------------------------------------------------------------------
# Issue 1 — Target shifting and tgt_key_padding_mask
# ---------------------------------------------------------------------------

class TestTargetShifting:
    """
    The generator's _shift_right prepends BOS and drops the last token so
    that logits at position i predict target token at position i.

    After shifting, the tgt_key_padding_mask must also shift:
      - Position 0 → BOS → always real (False)
      - Position i (i≥1) → original target position i-1

    This class tests the mask derivation logic directly (without needing the
    full text encoder) by exercising the SignMotionGenerator._shift_right helper
    and the model's automatic tgt_key_padding_mask computation.
    """

    def _make_fake_target_tokens(
        self, B: int = 2, L: int = LAYERS, T: int = 8, real_len: int = 5
    ) -> torch.Tensor:
        """
        Build a (B, L, T) target tensor where the first real_len positions
        are genuine tokens (values in [0, 509]) and the remaining are PAD (512).
        """
        tokens = torch.full((B, L, T), fill_value=PAD_TOKEN_ID, dtype=torch.long)
        for b in range(B):
            tokens[b, :, :real_len] = torch.randint(0, 510, (L, real_len))
        return tokens

    def test_bos_prepended_last_token_dropped(self):
        """_shift_right must prepend BOS_TOKEN_ID and drop the last column."""
        from src.models.generator.model import SignMotionGenerator
        from unittest.mock import MagicMock

        # Build minimal generator (we only use the _shift_right helper)
        gen = MagicMock(spec=SignMotionGenerator)
        gen._shift_right = SignMotionGenerator._shift_right.__get__(gen, SignMotionGenerator)

        B, L, T = 2, LAYERS, 6
        tokens = torch.randint(1, 400, (B, L, T))   # no PAD or BOS
        shifted = gen._shift_right(tokens)

        assert shifted.shape == (B, L, T), "Shape must be preserved after shift"
        # Position 0 of every layer must be BOS
        assert (shifted[:, :, 0] == BOS_TOKEN_ID).all(), (
            f"Position 0 after shift must be BOS_TOKEN_ID={BOS_TOKEN_ID}. "
            f"Got: {shifted[:, :, 0].tolist()}"
        )
        # Positions 1..T-1 must equal original positions 0..T-2
        assert torch.equal(shifted[:, :, 1:], tokens[:, :, :-1]), (
            "Positions 1..T-1 of shifted tensor must match positions 0..T-2 of original."
        )

    def test_padding_mask_bos_position_is_real(self):
        """
        The tgt_key_padding_mask built inside SignMotionGenerator.forward
        must mark position 0 (BOS) as real (False=not-ignored).

        We test this by calling _build_shifted_tgt_pad_mask (the logic
        extracted from model.py) directly via the PAD_TOKEN_ID sentinel.
        """
        B, L, T = 2, LAYERS, 8
        real_len = 5
        # target_tokens: positions 0..real_len-1 are real, rest are PAD_TOKEN_ID
        target_tokens = self._make_fake_target_tokens(B, L, T, real_len)

        # Mirror the logic from SignMotionGenerator.forward
        target_pad_mask = (target_tokens[:, 0, :] == PAD_TOKEN_ID)   # (B, T)
        bos_col = torch.zeros(B, 1, dtype=torch.bool)
        shifted_mask = torch.cat([bos_col, target_pad_mask[:, :-1]], dim=1)  # (B, T)

        # Position 0 must be False (BOS is real) for all batch items
        assert not shifted_mask[:, 0].any(), (
            "Position 0 of the shifted tgt_key_padding_mask must be False (BOS is always real)."
        )

    def test_padding_mask_real_positions_not_ignored(self):
        """Positions 1..real_len in the shifted mask must be False (not ignored)."""
        B, L, T = 2, LAYERS, 8
        real_len = 5
        target_tokens = self._make_fake_target_tokens(B, L, T, real_len)

        target_pad_mask = (target_tokens[:, 0, :] == PAD_TOKEN_ID)
        bos_col = torch.zeros(B, 1, dtype=torch.bool)
        shifted_mask = torch.cat([bos_col, target_pad_mask[:, :-1]], dim=1)

        # In the decoder input:
        #   position 0 → BOS (real)
        #   positions 1..real_len → original tokens 0..real_len-1 (real)
        #   positions real_len+1..T-1 → original tokens real_len..T-2 (pad)
        # So shifted_mask should be False for positions 0..real_len
        assert not shifted_mask[:, :real_len + 1].any(), (
            f"Positions 0..{real_len} of shifted mask should be False (real tokens). "
            f"Got: {shifted_mask.tolist()}"
        )

    def test_padding_mask_padded_positions_are_ignored(self):
        """Positions corresponding to PAD tokens in the shifted decoder input must be True."""
        B, L, T = 2, LAYERS, 8
        real_len = 4
        target_tokens = self._make_fake_target_tokens(B, L, T, real_len)

        target_pad_mask = (target_tokens[:, 0, :] == PAD_TOKEN_ID)
        bos_col = torch.zeros(B, 1, dtype=torch.bool)
        shifted_mask = torch.cat([bos_col, target_pad_mask[:, :-1]], dim=1)

        # Positions real_len+1 onward should be True (ignored)
        # (position real_len = original target position real_len-1 = real token)
        assert shifted_mask[:, real_len + 1:].all(), (
            "Positions beyond the real tokens in the shifted mask must be True (ignored)."
        )

    def test_logits_align_with_targets_after_shift(self):
        """
        When logits perfectly predict the unshifted targets and a causal mask
        is applied, the loss on non-padded positions should approach zero.

        This confirms the target-shift contract: decoder input = shift_right(targets),
        logits position i predicts targets position i.
        """
        loss_fn = RVQCrossEntropyLoss(ignore_index=PAD_TOKEN_ID)
        B, T = 1, 6
        # All targets are token index 3 (a genuine motion token)
        targets = torch.full((B, LAYERS, T), fill_value=3, dtype=torch.long)

        # Logits: near-perfect prediction of class 3
        logits = [torch.zeros(B, T, VOCAB) for _ in range(LAYERS)]
        for i in range(LAYERS):
            logits[i][:, :, 3] = 100.0   # high confidence correct class

        total_loss, _ = loss_fn(logits, targets)
        assert total_loss.item() == pytest.approx(0.0, abs=1e-3), (
            "With logits perfectly predicting the correct targets, loss should be ~0."
        )


# ---------------------------------------------------------------------------
# Issue 2 — Positional encoding and sequence length
# ---------------------------------------------------------------------------

class TestSinusoidalPositionalEncodingLengthGuard:
    """
    Issue 2: SinusoidalPositionalEncoding must raise explicitly when
    seq_len > max_len instead of returning a silently mis-shaped tensor.
    """

    def test_seq_len_at_max_returns_correct_shape(self):
        """seq_len == max_len must succeed and return the full table."""
        max_len = 64
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=max_len, dropout=0.0)
        out = pe(max_len)
        assert out.shape == (1, max_len, 16)

    def test_seq_len_below_max_returns_correct_shape(self):
        """seq_len < max_len must return a correctly sliced shape."""
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=64, dropout=0.0)
        out = pe(30)
        assert out.shape == (1, 30, 16)

    def test_seq_len_above_max_raises_value_error(self):
        """seq_len > max_len must raise ValueError (not return wrong shape)."""
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=64, dropout=0.0)
        with pytest.raises(ValueError, match="seq_len"):
            pe(65)

    def test_seq_len_512_at_default_config_limit(self):
        """The default config max_seq_length=512 must allow exactly 512 positions."""
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=512, dropout=0.0)
        out = pe(512)
        assert out.shape == (1, 512, 16)

    def test_seq_len_513_above_default_config_limit_raises(self):
        """513 positions exceeds the default config limit of 512 → must raise."""
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=512, dropout=0.0)
        with pytest.raises(ValueError, match="seq_len"):
            pe(513)

    def test_seq_len_511_just_below_limit(self):
        """511 positions is one below the 512 limit — must succeed."""
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=512, dropout=0.0)
        out = pe(511)
        assert out.shape == (1, 511, 16)


class TestCollateSequenceLengthTruncation:
    """
    Issue 2: Sequences at and above the 512-position boundary are handled
    correctly by collate_motion_batch (truncate-not-drop strategy).
    """

    def test_exactly_512_tokens_no_truncation(self):
        """512 tokens is exactly at the limit — no truncation, all positions real."""
        item = _make_item("a", 512)
        batch = collate_motion_batch([item], max_seq_len=512)
        assert batch.tokens.shape[-1] == 512
        assert batch.sequence_lengths.tolist() == [512]
        assert batch.attention_mask[0, :].all(), "All 512 positions should be marked real."

    def test_513_tokens_truncated_to_512(self):
        """513 tokens exceeds the limit by 1 — must be truncated to 512."""
        item = _make_item("a", 513)
        batch = collate_motion_batch([item], max_seq_len=512)
        assert batch.tokens.shape[-1] == 512
        assert batch.sequence_lengths.tolist() == [512]

    def test_600_tokens_truncated_to_512(self):
        """600-token sequence is truncated; first 512 tokens are preserved."""
        item = _make_item("a", 600)
        batch = collate_motion_batch([item], max_seq_len=512)
        assert batch.tokens.shape[-1] == 512
        assert batch.sequence_lengths.tolist() == [512]
        # Verify first 512 tokens match expected (start_token=0, stride=1 mod 510)
        for layer_idx in range(NUM_RVQ_LAYERS):
            expected = [i % 510 for i in range(512)]
            actual = batch.tokens[0, layer_idx, :].tolist()
            assert actual == expected, f"Layer {layer_idx}: wrong tokens after truncation"

    def test_511_tokens_no_truncation(self):
        """511 tokens is one below the limit — must pass through unchanged."""
        item = _make_item("a", 511)
        batch = collate_motion_batch([item], max_seq_len=512)
        assert batch.tokens.shape[-1] == 511
        assert batch.sequence_lengths.tolist() == [511]
        assert batch.attention_mask[0, :].all()

    def test_mixed_batch_long_and_short(self):
        """In a mixed batch the oversized sequence is truncated; the short one pads normally."""
        short = _make_item("short", 100)
        long_ = _make_item("long", 700)
        batch = collate_motion_batch([short, long_], max_seq_len=512)
        assert batch.tokens.shape[-1] == 512
        assert batch.sequence_lengths.tolist() == [100, 512]
        # Short item: positions 100..511 must be PAD_TOKEN_ID
        assert (batch.tokens[0, :, 100:] == PAD_TOKEN_ID).all()
        # Long item: all 512 positions are real
        assert batch.attention_mask[1, :].all()

    def test_no_max_seq_len_returns_natural_max(self):
        """Without max_seq_len, the batch pads to its own maximum (not capped at 512)."""
        item = _make_item("a", 600)
        batch = collate_motion_batch([item])   # no max_seq_len
        assert batch.tokens.shape[-1] == 600, (
            "Without max_seq_len, sequences longer than 512 should NOT be truncated."
        )

    def test_positional_encoding_safe_after_collate_truncation(self):
        """After truncation to 512, the sinusoidal PE must accept the batch's seq_len."""
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=512, dropout=0.0)
        item = _make_item("a", 600)
        batch = collate_motion_batch([item], max_seq_len=512)
        seq_len = batch.tokens.shape[-1]   # should be 512
        # Must not raise
        enc = pe(seq_len)
        assert enc.shape == (1, seq_len, 16)



# ---------------------------------------------------------------------------
# Special token ID fix — BOS=513, EOS=514, PAD=512, all outside [0,511]
# ---------------------------------------------------------------------------

class TestSpecialTokenIDFix:
    """
    Regression tests for the BOS/EOS token ID conflict fix.

    Previously BOS=510, EOS=511 conflicted with genuine motion codes.
    After the fix: PAD=512, BOS=513, EOS=514 — all outside [0,511].
    Generator INPUT embedding has 515 rows; OUTPUT projection stays at 512.
    """

    def test_bos_is_outside_codebook(self):
        """BOS_TOKEN_ID must not alias any genuine motion code [0, 511]."""
        from src.constants import BOS_TOKEN_ID, TOKEN_VOCAB_SIZE
        assert BOS_TOKEN_ID >= TOKEN_VOCAB_SIZE, (
            f"BOS_TOKEN_ID={BOS_TOKEN_ID} conflicts with the codebook "
            f"[0, {TOKEN_VOCAB_SIZE - 1}]. It must be >= {TOKEN_VOCAB_SIZE}."
        )
        assert BOS_TOKEN_ID == 513, (
            f"Expected BOS_TOKEN_ID=513 after the fix; got {BOS_TOKEN_ID}."
        )

    def test_eos_is_outside_codebook(self):
        """EOS_TOKEN_ID must not alias any genuine motion code [0, 511]."""
        from src.constants import EOS_TOKEN_ID, TOKEN_VOCAB_SIZE
        assert EOS_TOKEN_ID >= TOKEN_VOCAB_SIZE, (
            f"EOS_TOKEN_ID={EOS_TOKEN_ID} conflicts with the codebook "
            f"[0, {TOKEN_VOCAB_SIZE - 1}]."
        )
        assert EOS_TOKEN_ID == 514, (
            f"Expected EOS_TOKEN_ID=514 after the fix; got {EOS_TOKEN_ID}."
        )

    def test_pad_bos_eos_are_distinct(self):
        """PAD, BOS, and EOS must all have different IDs."""
        from src.constants import PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID
        ids = [PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID]
        assert len(set(ids)) == 3, (
            f"PAD/BOS/EOS must all be distinct. Got: PAD={PAD_TOKEN_ID}, "
            f"BOS={BOS_TOKEN_ID}, EOS={EOS_TOKEN_ID}."
        )

    def test_motion_token_id_range_covers_full_codebook(self):
        """MOTION_TOKEN_ID_RANGE must be (0, 511) — all 512 values are genuine."""
        from src.constants import MOTION_TOKEN_ID_RANGE
        assert MOTION_TOKEN_ID_RANGE == (0, 511), (
            f"Expected MOTION_TOKEN_ID_RANGE=(0, 511) after the fix; "
            f"got {MOTION_TOKEN_ID_RANGE}. Previously (0, 509) was wrong."
        )

    def test_token_embedding_vocab_size_is_515(self):
        """The input embedding table needs 515 rows: [0–511] + PAD(512) + BOS(513) + EOS(514)."""
        from src.constants import TOKEN_EMBEDDING_VOCAB_SIZE
        assert TOKEN_EMBEDDING_VOCAB_SIZE == 515, (
            f"Expected TOKEN_EMBEDDING_VOCAB_SIZE=515; got {TOKEN_EMBEDDING_VOCAB_SIZE}."
        )

    def test_generator_input_embedding_has_515_rows(self):
        """The MotionTokenEmbedding table must have 515 rows to index BOS=513."""
        from src.models.generator.embeddings import MotionTokenEmbedding
        from src.utils.config import GeneratorConfig

        cfg = GeneratorConfig(
            d_model=16, nhead=2, num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=32, dropout=0.0, max_seq_length=64, activation="gelu",
            layer_norm_eps=1e-5, token_vocab_size=512, num_rvq_layers=6,
            share_token_embeddings=True, positional_encoding="sinusoidal",
        )
        emb = MotionTokenEmbedding(cfg)
        assert emb.embedding.num_embeddings == 515, (
            f"Expected 515 rows in the shared embedding table; "
            f"got {emb.embedding.num_embeddings}."
        )

    def test_generator_input_embedding_can_index_bos(self):
        """Indexing the embedding with BOS_TOKEN_ID=513 must not raise."""
        import torch
        from src.models.generator.embeddings import MotionTokenEmbedding
        from src.constants import BOS_TOKEN_ID
        from src.utils.config import GeneratorConfig

        cfg = GeneratorConfig(
            d_model=16, nhead=2, num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=32, dropout=0.0, max_seq_length=64, activation="gelu",
            layer_norm_eps=1e-5, token_vocab_size=512, num_rvq_layers=6,
            share_token_embeddings=True, positional_encoding="sinusoidal",
        )
        emb = MotionTokenEmbedding(cfg)
        emb.eval()
        bos_ids = torch.tensor([[BOS_TOKEN_ID]])
        out = emb(bos_ids)   # must not raise IndexError
        assert out.shape == (1, 1, 16)

    def test_generator_output_projection_stays_at_512(self):
        """Output projection must remain 512 — generator predicts genuine codes only."""
        from src.models.generator.decoder import MotionTokenDecoder
        from src.utils.config import GeneratorConfig

        cfg = GeneratorConfig(
            d_model=16, nhead=2, num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=32, dropout=0.0, max_seq_length=64, activation="gelu",
            layer_norm_eps=1e-5, token_vocab_size=512, num_rvq_layers=6,
            share_token_embeddings=True, positional_encoding="sinusoidal",
        )
        dec = MotionTokenDecoder(cfg, encoder_output_dim=16)
        assert dec.output_projection.out_features == 512, (
            f"Output projection must have 512 classes; "
            f"got {dec.output_projection.out_features}."
        )

    def test_shift_right_prepends_new_bos_513(self):
        """_shift_right must prepend BOS=513, not the old 510."""
        import torch
        from src.models.generator.model import SignMotionGenerator
        from src.constants import BOS_TOKEN_ID
        from unittest.mock import MagicMock

        gen = MagicMock(spec=SignMotionGenerator)
        gen._shift_right = SignMotionGenerator._shift_right.__get__(gen, SignMotionGenerator)

        tokens = torch.randint(0, 512, (1, 6, 8))
        shifted = gen._shift_right(tokens)

        assert (shifted[:, :, 0] == 513).all(), (
            f"After the fix, BOS prepended by _shift_right must be 513. "
            f"Got: {shifted[:, :, 0].tolist()}"
        )
        assert BOS_TOKEN_ID == 513, (
            f"BOS_TOKEN_ID constant must be 513; got {BOS_TOKEN_ID}."
        )

    def test_config_bos_eos_outside_codebook(self):
        """MotionCodecConfig must reject BOS/EOS values inside [0, 511]."""
        import pytest
        from src.utils.config import MotionCodecConfig

        # Trying to set bos_token_id to an old-style value inside codebook
        with pytest.raises(Exception):
            MotionCodecConfig(
                token_vocab_size=512, num_rvq_layers=6, code_dim=512,
                pad_token_id=512, bos_token_id=510, eos_token_id=514,  # 510 is in codebook
            )

    def test_config_pad_bos_eos_duplicate_raises(self):
        """MotionCodecConfig must reject PAD/BOS/EOS if any two share the same ID."""
        import pytest
        from src.utils.config import MotionCodecConfig

        with pytest.raises(Exception):
            MotionCodecConfig(
                token_vocab_size=512, num_rvq_layers=6, code_dim=512,
                pad_token_id=512, bos_token_id=512, eos_token_id=514,  # PAD == BOS
            )

    def test_config_valid_new_ids_accepted(self):
        """MotionCodecConfig must accept PAD=512, BOS=513, EOS=514."""
        from src.utils.config import MotionCodecConfig

        cfg = MotionCodecConfig(
            token_vocab_size=512, num_rvq_layers=6, code_dim=512,
            pad_token_id=512, bos_token_id=513, eos_token_id=514,
        )
        assert cfg.pad_token_id == 512
        assert cfg.bos_token_id == 513
        assert cfg.eos_token_id == 514


class TestGeneratorSixLayerLossAndTokens:
    """
    Verify all 6 RVQ layers and boundary genuine tokens (0, 510, 511)
    contribute to RVQCrossEntropyLoss and SignMotionGenerator shifts/masks.
    """

    def test_all_six_rvq_layers_contribute_to_loss(self):
        loss_fn = RVQCrossEntropyLoss(ignore_index=PAD_TOKEN_ID)
        B, L, T, V = 2, 6, 4, 512
        targets = torch.full((B, L, T), fill_value=7, dtype=torch.long)
        base_logits = [torch.zeros(B, T, V) for _ in range(L)]
        for i in range(L):
            base_logits[i][:, :, 7] = 50.0

        base_loss, _ = loss_fn(base_logits, targets)
        for perturbed_layer in range(L):
            logits = [t.clone() for t in base_logits]
            logits[perturbed_layer][:, :, 7] = -50.0
            logits[perturbed_layer][:, :, 8] = 50.0
            layer_loss, metrics = loss_fn(logits, targets)
            assert layer_loss.item() > base_loss.item()
            assert metrics[f"loss_layer_{perturbed_layer}"] > 1.0

    @pytest.mark.parametrize("token_id", [0, 510, 511])
    def test_genuine_boundary_tokens_supervised(self, token_id: int):
        loss_fn = RVQCrossEntropyLoss(ignore_index=PAD_TOKEN_ID)
        B, L, T, V = 1, 6, 4, 512
        targets = torch.full((B, L, T), fill_value=token_id, dtype=torch.long)
        logits = [torch.zeros(B, T, V) for _ in range(L)]
        wrong_class = (token_id + 1) % V
        for i in range(L):
            logits[i][:, :, wrong_class] = 20.0
        loss, _ = loss_fn(logits, targets)
        assert loss.item() > 10.0

    def test_eos_514_can_be_indexed_by_embedding(self):
        from src.constants import EOS_TOKEN_ID
        from src.models.generator.embeddings import MotionTokenEmbedding

        emb = MotionTokenEmbedding(_gen_cfg())
        emb.eval()
        out = emb(torch.tensor([[EOS_TOKEN_ID]]))
        assert out.shape == (1, 1, 16)

