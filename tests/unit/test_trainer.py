"""
tests.unit.test_trainer
========================
Unit tests for ``src.training.trainer.Trainer``.

These tests mock the data pipeline and execute simple forward/backward
passes to ensure structural integrity of the Trainer.
"""
from __future__ import annotations

from unittest.mock import MagicMock
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.utils.config import SignMotionConfig
from src.data.collate import MotionBatch
from src.training.trainer import Trainer

# Mock components

class MockGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(10, 10) # dummy param

    def forward(self, input_ids, attention_mask, target_tokens):
        # Return dummy GeneratorOutput
        B, L, T = target_tokens.shape
        logits = [torch.randn(B, T, 512, requires_grad=True) for _ in range(L)]

        # Link logits to param for backward pass
        logits = [l + self.proj(torch.zeros(10)).sum() * 0.0 for l in logits]

        out = MagicMock()
        out.logits = logits
        return out

class MockCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(10, 10)

    def forward(self, tokens):
        B, L, T = tokens.shape
        return torch.randn(B, T, 512) + self.proj(torch.zeros(10)).sum() * 0.0

class MockDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(512, 668)

    def forward(self, x):
        return self.proj(x)


class MockTokenizer:
    """Stand-in for a HuggingFace tokenizer; avoids a real model download in tests."""

    def __call__(self, texts, **kwargs):
        batch_size = len(texts)
        seq_len = 8
        return {
            "input_ids": torch.randint(0, 100, (batch_size, seq_len)),
            "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
        }


def _make_dummy_loader(num_batches=2):
    batches = []
    for _ in range(num_batches):
        batch = MotionBatch(
            sample_ids=["test1", "test2"],
            sentences=["hello world", "goodbye world"],
            glosses=["HELLO WORLD", "GOODBYE WORLD"],
            tokens=torch.randint(0, 512, (2, 6, 10)),
            attention_mask=torch.ones(2, 10, dtype=torch.bool),
            sequence_lengths=torch.tensor([10, 10], dtype=torch.long),
        )
        batches.append(batch)
    return batches

def _make_config(tmpdir: str) -> SignMotionConfig:
    from src.utils.config import ConfigLoader

    cfg = ConfigLoader.load()
    cfg.training.num_epochs = 1
    cfg.training.batch_size = 2
    cfg.paths.checkpoint_dir = tmpdir
    return cfg


class TestTrainer:
    def test_instantiates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                codec=MockCodec(),
                decoder=MockDecoder(),
                train_loader=[],
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )
            assert trainer is not None

    def test_train_epoch_executes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            train_loader = _make_dummy_loader()

            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                codec=MockCodec(),
                decoder=MockDecoder(),
                train_loader=train_loader,
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )

            loss = trainer._train_epoch()
            assert loss >= 0.0

    def test_checkpointing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(tmpdir)
            trainer = Trainer(
                config=cfg,
                generator=MockGenerator(),
                codec=MockCodec(),
                decoder=MockDecoder(),
                train_loader=[],
                val_loader=[],
                device=torch.device("cpu"),
                tokenizer=MockTokenizer(),
            )

            trainer.save_checkpoint("test.pt")

            path = Path(tmpdir) / "test.pt"
            assert path.exists()

            # test load
            trainer.load_checkpoint(path)
            assert trainer.current_epoch == 1
