"""
tests.unit.test_trainer
========================
Unit tests for generator-only ``src.training.trainer.Trainer`` and
``scripts.train`` entrypoint helpers.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from src.constants import BOS_TOKEN_ID, EOS_TOKEN_ID, NUM_RVQ_LAYERS, PAD_TOKEN_ID, TOKEN_EMBEDDING_VOCAB_SIZE
from src.data.collate import MotionBatch
from src.data.dataset import MotionDatasetItem
from src.training.trainer import CHECKPOINT_FORMAT_VERSION, CheckpointCompatibilityError, Trainer
from src.types import MotionSample
from src.utils.config import ConfigLoader, SignMotionConfig


# ---------------------------------------------------------------------------
# Mock components
# ---------------------------------------------------------------------------


class MockFrozenTextEncoder(nn.Module):
    def __init__(self, output_dim: int = 16):
        super().__init__()
        self._model = nn.Linear(8, output_dim)
        for p in self._model.parameters():
            p.requires_grad = False
        self._model.eval()
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)


class MockGenerator(nn.Module):
    def __init__(self, embed_rows: int = TOKEN_EMBEDDING_VOCAB_SIZE):
        super().__init__()
        self.text_encoder = MockFrozenTextEncoder(output_dim=16)
        pad_idx = PAD_TOKEN_ID if embed_rows > PAD_TOKEN_ID else 0
        self.embed = nn.Embedding(embed_rows, 16, padding_idx=pad_idx)
        self.proj = nn.Linear(16, 512)
        self.forward_calls = 0

    def forward(self, input_ids, attention_mask, target_tokens):
        self.forward_calls += 1
        B, L, T = target_tokens.shape
        logits = []
        for layer_idx in range(L):
            emb = self.embed(target_tokens[:, layer_idx, :])
            logits.append(self.proj(emb))
        out = MagicMock()
        out.logits = logits
        return out


class MockCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(10, 10)
        self.called = False

    def forward(self, tokens):
        self.called = True
        raise AssertionError("MotionCodec.forward must not be called in generator-only training.")


class MockDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(512, 668)
        self.called = False

    def forward(self, x):
        self.called = True
        raise AssertionError("MLPMotionDecoder.forward must not be called in generator-only training.")


class MockTokenizer:
    """Stand-in for a HuggingFace tokenizer; avoids model downloads in tests."""

    def __call__(self, texts, **kwargs):
        batch_size = len(texts)
        seq_len = 8
        return {
            "input_ids": torch.randint(0, 100, (batch_size, seq_len)),
            "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
        }


def _make_dummy_loader(num_batches: int = 2, seq_len: int = 10, batch_size: int = 2):
    batches = []
    for _ in range(num_batches):
        tokens = torch.randint(0, 512, (batch_size, NUM_RVQ_LAYERS, seq_len))
        # Ensure genuine boundary tokens 0, 510, 511 appear cleanly
        tokens[0, 0, 0] = 0
        tokens[0, 0, 1] = 510
        tokens[0, 0, 2] = 511
        batch = MotionBatch(
            sample_ids=[f"test_{i}" for i in range(batch_size)],
            sentences=["hello world"] * batch_size,
            glosses=["HELLO WORLD"] * batch_size,
            tokens=tokens,
            attention_mask=torch.ones(batch_size, seq_len, dtype=torch.bool),
            sequence_lengths=torch.full((batch_size,), seq_len, dtype=torch.long),
        )
        batches.append(batch)
    return batches


def _make_config(tmpdir: str, **training_overrides) -> SignMotionConfig:
    cfg = ConfigLoader.load()
    cfg.training.num_epochs = 1
    cfg.training.batch_size = 2
    cfg.training.warmup_steps = 2
    cfg.paths.checkpoint_dir = tmpdir
    for k, v in training_overrides.items():
        setattr(cfg.training, k, v)
    return cfg


# ---------------------------------------------------------------------------
# Core Trainer Tests
# ---------------------------------------------------------------------------


class TestTrainerCore:
    def test_instantiates_generator_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=[],
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            assert trainer is not None

    def test_optimizer_includes_only_trainable_generator_params(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            gen = MockGenerator()
            codec = MockCodec()
            decoder = MockDecoder()
            train_loader = _make_dummy_loader(num_batches=1)

            trainer = Trainer(
                config=cfg,
                generator=gen,
                codec=codec,
                decoder=decoder,
                train_loader=train_loader,
                val_loader=train_loader,
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )

            opt_param_ids = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
            expected_gen_trainable = {
                id(p) for p in gen.parameters() if p.requires_grad
            }
            frozen_enc_ids = {id(p) for p in gen.text_encoder.parameters()}
            codec_ids = {id(p) for p in codec.parameters()}
            decoder_ids = {id(p) for p in decoder.parameters()}

            assert opt_param_ids == expected_gen_trainable
            assert opt_param_ids.isdisjoint(frozen_enc_ids)
            assert opt_param_ids.isdisjoint(codec_ids)
            assert opt_param_ids.isdisjoint(decoder_ids)

            # Forward & validation must execute without calling codec/decoder
            trainer.train()
            assert not codec.called
            assert not decoder.called

    def test_frozen_encoder_stays_in_eval_during_train_epoch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            gen = MockGenerator()
            train_loader = _make_dummy_loader(num_batches=1)
            trainer = Trainer(
                config=cfg,
                generator=gen,
                train_loader=train_loader,
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            trainer._train_epoch()
            assert gen.training is True
            assert gen.text_encoder.training is False
            assert gen.text_encoder._model.training is False

    def test_empty_dataloaders_handled_gracefully(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir, num_epochs=2)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=[],
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            assert trainer._train_epoch() == 0.0
            assert trainer.validate() == float("inf")
            trainer.train()  # must not crash with ZeroDivisionError
            assert trainer.global_step == 0

    def test_validation_uses_no_grad_and_does_not_update_weights(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            gen = MockGenerator()
            before = {k: v.detach().clone() for k, v in gen.state_dict().items()}
            val_loader = _make_dummy_loader(num_batches=2)
            trainer = Trainer(
                config=cfg,
                generator=gen,
                train_loader=[],
                val_loader=val_loader,
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            val_loss = trainer.validate()
            assert math.isfinite(val_loss)
            assert gen.training is False
            for k, v in gen.state_dict().items():
                assert torch.equal(v, before[k]), f"Validation mutated parameter {k}"
            for p in gen.parameters():
                assert p.grad is None


# ---------------------------------------------------------------------------
# Gradient Accumulation, Scheduler Sync & AMP / Non-finite Safety
# ---------------------------------------------------------------------------


class TestAccumulationAndSync:
    def test_scheduler_total_steps_counts_incomplete_final_group(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir, num_epochs=3, accumulate_grad_batches=4)
            train_loader = _make_dummy_loader(num_batches=5)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=train_loader,
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            # 5 batches / accum 4 = ceil(5/4) = 2 updates/epoch * 3 epochs = 6
            assert trainer.total_scheduler_steps == 6

    def test_incomplete_accumulation_group_normalization_exact(self, monkeypatch):
        """
        5 batches with accum=3 has group sizes [3, 2]. Group 2 must scale by 1/2
        (not 1/3) so its gradient magnitude equals averaging batches 3 and 4 directly.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            torch.manual_seed(0)
            tail_batches = _make_dummy_loader(num_batches=2, seq_len=6, batch_size=2)
            full_batches = _make_dummy_loader(num_batches=3, seq_len=6, batch_size=2) + tail_batches

            cfg_ref = _make_config(tmpdir + "_ref", accumulate_grad_batches=2)
            gen_ref = MockGenerator()
            gen_state = copy.deepcopy(gen_ref.state_dict())
            trainer_ref = Trainer(
                config=cfg_ref,
                generator=gen_ref,
                train_loader=tail_batches,
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            captured_ref = {}
            orig_clip = torch.nn.utils.clip_grad_norm_

            def _capture_ref(params, max_norm, *a, **kw):
                captured_ref["grad"] = gen_ref.proj.weight.grad.detach().clone()
                return orig_clip(params, max_norm, *a, **kw)

            monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _capture_ref)
            trainer_ref._train_epoch()

            cfg_test = _make_config(tmpdir + "_test", accumulate_grad_batches=3)
            gen_test = MockGenerator()
            gen_test.load_state_dict(gen_state)
            trainer_test = Trainer(
                config=cfg_test,
                generator=gen_test,
                train_loader=full_batches,
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            step_grads = []

            def _capture_and_freeze(params, max_norm, *a, **kw):
                step_grads.append(gen_test.proj.weight.grad.detach().clone())
                # Keep weights identical before group 2 by skipping step via nan norm or capturing cleanly:
                return torch.tensor(0.0)

            monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _capture_and_freeze)
            # Keep weights unchanged across step 1 so group 2 sees identical initial weights
            monkeypatch.setattr(trainer_test.optimizer, "step", lambda *a, **kw: None)
            trainer_test._train_epoch()

            assert len(step_grads) == 2
            assert torch.allclose(step_grads[1], captured_ref["grad"], atol=1e-5)

    def test_amp_skipped_update_does_not_advance_scheduler_or_global_step(self):
        class OverflowMockScaler:
            """Simulates AMP GradScaler detecting inf/nan and backing off scale."""

            def __init__(self):
                self._scale = 65536.0
                self.step_calls = 0

            def get_scale(self):
                return self._scale

            def scale(self, loss):
                return loss

            def unscale_(self, optimizer):
                pass

            def step(self, optimizer):
                # Simulates skipping optimizer.step() due to found_inf
                self.step_calls += 1

            def update(self):
                # Scale drops on overflow -> signals step was skipped
                self._scale *= 0.5

            def state_dict(self):
                return {"scale": self._scale}

            def load_state_dict(self, state):
                self._scale = state["scale"]

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir, num_epochs=1, warmup_steps=5)
            gen = MockGenerator()
            before_weights = gen.proj.weight.detach().clone()
            scaler = OverflowMockScaler()
            trainer = Trainer(
                config=cfg,
                generator=gen,
                train_loader=_make_dummy_loader(num_batches=2),
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
                scaler=scaler,
            )
            initial_lr = trainer.scheduler.get_last_lr()[0]
            trainer._train_epoch()

            assert scaler.step_calls == 2
            assert trainer.global_step == 0
            assert trainer.skipped_steps == 2
            assert trainer.scheduler.get_last_lr()[0] == initial_lr
            assert torch.equal(gen.proj.weight, before_weights)

    def test_non_finite_gradient_skips_optimizer_and_scheduler(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir, warmup_steps=5)
            gen = MockGenerator()
            before_weights = gen.proj.weight.detach().clone()
            trainer = Trainer(
                config=cfg,
                generator=gen,
                train_loader=_make_dummy_loader(num_batches=1),
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            # Inject NaN gradient right before clipping inside _step_optimizer_and_scheduler
            gen.proj.weight.grad = torch.full_like(gen.proj.weight, float("nan"))
            stepped = trainer._step_optimizer_and_scheduler(
                batch_idx=0, num_batches=1, has_valid_grads=True
            )
            assert stepped is False
            assert trainer.global_step == 0
            assert trainer.skipped_steps == 1
            assert torch.equal(gen.proj.weight, before_weights)


# ---------------------------------------------------------------------------
# Versioned Checkpointing, Early Stopping, Interrupted & Legacy Handling
# ---------------------------------------------------------------------------


class TestCheckpointingAndRecovery:
    def test_save_and_load_v2_checkpoint_restores_all_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir, num_epochs=2, save_every_n_epochs=1, early_stopping_patience=5)
            train_loader = _make_dummy_loader(num_batches=2)
            val_loader = _make_dummy_loader(num_batches=1)

            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=train_loader,
                val_loader=val_loader,
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            trainer.train()

            latest_path = Path(tmpdir) / "latest.pt"
            best_path = Path(tmpdir) / "best.pt"
            assert latest_path.exists()
            assert best_path.exists()

            payload = Trainer.verify_checkpoint(latest_path)
            assert payload["checkpoint_version"] == CHECKPOINT_FORMAT_VERSION
            assert payload["completed_epoch"] is True
            assert "codec" not in payload
            assert "decoder" not in payload
            assert payload["token_vocab"]["embedding_vocab_size"] == 515

            # Restore into a fresh trainer
            cfg_resume = _make_config(tmpdir, num_epochs=3, early_stopping_patience=5)
            resumed = Trainer(
                config=cfg_resume,
                generator=MockGenerator(),
                train_loader=train_loader,
                val_loader=val_loader,
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            resumed.load_checkpoint(latest_path)
            assert resumed.current_epoch == 2
            assert resumed.global_step == trainer.global_step
            assert resumed.best_val_loss == pytest.approx(trainer.best_val_loss)
            assert resumed.epochs_without_improvement == trainer.epochs_without_improvement

    def test_early_stopping_state_restored_across_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir, num_epochs=5, early_stopping_patience=3)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=_make_dummy_loader(num_batches=1),
                val_loader=_make_dummy_loader(num_batches=1),
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            trainer.current_epoch = 1
            trainer.best_val_loss = 0.01  # unreachable so val_loss won't beat it
            trainer.epochs_without_improvement = 2
            ckpt = trainer.save_checkpoint("latest.pt", completed_epoch=True)

            resumed = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=_make_dummy_loader(num_batches=1),
                val_loader=_make_dummy_loader(num_batches=1),
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            resumed.load_checkpoint(ckpt)
            assert resumed.epochs_without_improvement == 2
            assert resumed.current_epoch == 2

            # One non-improving epoch should immediately reach patience=3 and stop
            resumed.train()
            assert resumed.current_epoch == 2
            assert resumed.epochs_without_improvement == 3

    def test_interrupted_checkpoint_does_not_skip_unfinished_epoch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir, num_epochs=3)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=_make_dummy_loader(num_batches=4),
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            trainer.current_epoch = 1
            ckpt = trainer.save_checkpoint(
                "interrupted.pt",
                completed_epoch=False,
                batch_idx=1,
                num_batches=4,
            )

            resumed = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=_make_dummy_loader(num_batches=4),
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            resumed.load_checkpoint(ckpt)
            assert resumed.resumed_from_interrupted_epoch is True
            # Must restart epoch 1 (NOT jump to epoch 2 and skip unfinished batches)
            assert resumed.current_epoch == 1

    def test_rejects_legacy_checkpoint_with_clear_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=[],
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            legacy_path = Path(tmpdir) / "legacy_best.pt"
            torch.save(
                {
                    "epoch": 0,
                    "global_step": 4,
                    "best_val_loss": 40.0,
                    "generator": MockGenerator(embed_rows=512).state_dict(),
                    "codec": {},
                    "decoder": {},
                    "optimizer": {},
                    "scheduler": {},
                },
                legacy_path,
            )

            with pytest.raises(CheckpointCompatibilityError, match="legacy"):
                trainer.load_checkpoint(legacy_path)

    def test_rejects_mismatched_embedding_vocab_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=[],
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            mismatch_path = Path(tmpdir) / "mismatch.pt"
            meta = trainer._expected_token_vocab_metadata()
            torch.save(
                {
                    "checkpoint_version": CHECKPOINT_FORMAT_VERSION,
                    "architecture": "signmotion_generator_only",
                    "token_vocab": meta,
                    "epoch": 0,
                    "completed_epoch": True,
                    "generator": MockGenerator(embed_rows=512).state_dict(),
                    "optimizer": {},
                    "scheduler": {},
                },
                mismatch_path,
            )

            with pytest.raises(CheckpointCompatibilityError, match="shape mismatch"):
                trainer.load_checkpoint(mismatch_path)

    def test_rejects_corrupted_checkpoint_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                train_loader=[],
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            corrupt_path = Path(tmpdir) / "interrupted.pt"
            corrupt_path.write_bytes(b"corrupted non-pickle bytes")

            with pytest.raises(CheckpointCompatibilityError, match="corrupted"):
                trainer.load_checkpoint(corrupt_path)


# ---------------------------------------------------------------------------
# Entrypoint & Config Verification
# ---------------------------------------------------------------------------


class TestTrainEntrypoint:
    def test_build_dataloaders_enforces_512_cap_and_splits_train_only(self, phase3_config):
        from scripts.train import build_dataloaders
        from src.data.preprocessor import Preprocessor
        from torch.utils.data import Subset

        cfg = phase3_config
        cfg.data.max_token_length = 512
        cfg.model.generator.max_seq_length = 512
        Preprocessor(cfg).run(split="train")

        train_loader, val_loader, meta = build_dataloaders(cfg, smoke_test=False)
        assert meta["effective_max_seq_len"] == 512
        assert isinstance(train_loader.dataset, Subset)
        assert isinstance(val_loader.dataset, Subset)
        train_ids = set(train_loader.dataset.indices)
        val_ids = set(val_loader.dataset.indices)
        assert train_ids.isdisjoint(val_ids)

    def test_smoke_subset_includes_longest_sequence(self):
        from scripts.train import _subset_with_long_sequence
        from torch.utils.data import Subset

        items = []
        for idx, length in enumerate([20, 30, 600, 40, 50]):
            sample = MotionSample.from_lists(
                sentence=f"sentence {idx}",
                gloss=f"GLOSS {idx}",
                base_tokens=[i % 512 for i in range(length)],
                residual_tokens=[[i % 512 for i in range(length)] for _ in range(5)],
                sample_id=f"s{idx}",
            )
            items.append(
                MotionDatasetItem(
                    sample_id=f"s{idx}",
                    sentence=sample.sentence,
                    gloss=sample.gloss,
                    motion_sample=sample,
                )
            )
        base_subset = Subset(items, list(range(len(items))))
        smoke_sub = _subset_with_long_sequence(base_subset, target_count=3, max_seq_len=512)
        lengths = [smoke_sub.dataset[i].motion_sample.sequence_length for i in smoke_sub.indices]
        assert 600 in lengths

    def test_colab_t4_config_loads_and_matches_token_contract(self):
        cfg = ConfigLoader.load("configs/colab_t4.yaml")
        assert cfg.data.max_token_length == 512
        assert cfg.model.generator.max_seq_length == 512
        assert cfg.training.batch_size * cfg.training.accumulate_grad_batches == 32
        assert cfg.model.motion_codec.pad_token_id == PAD_TOKEN_ID == 512
        assert cfg.model.motion_codec.bos_token_id == BOS_TOKEN_ID == 513
        assert cfg.model.motion_codec.eos_token_id == EOS_TOKEN_ID == 514

    def test_run_smoke_test_end_to_end_isolated(self, phase3_config, monkeypatch):
        import transformers
        from scripts.train import run_smoke_test
        from src.data.preprocessor import Preprocessor
        from src.models.generator.model import SignMotionGenerator

        cfg = phase3_config
        cfg.data.max_token_length = 512
        cfg.model.generator.max_seq_length = 512
        Preprocessor(cfg).run(split="train")

        def _fake_gen_from_config(_cfg):
            gen = MockGenerator()
            gen.num_parameters = lambda trainable_only=True: sum(
                p.numel() for p in gen.parameters() if (p.requires_grad or not trainable_only)
            )
            gen.text_encoder.num_parameters = lambda trainable_only=False: sum(
                p.numel() for p in gen.text_encoder.parameters()
                if (p.requires_grad or not trainable_only)
            )
            return gen

        monkeypatch.setattr(SignMotionGenerator, "from_config", staticmethod(_fake_gen_from_config))
        monkeypatch.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            staticmethod(lambda *a, **kw: MockTokenizer()),
        )

        # Should complete forward, backward, optimizer step, checkpoint save/resume & continuation
        run_smoke_test(config=cfg, device=torch.device("cpu"), smoke_samples=3)

