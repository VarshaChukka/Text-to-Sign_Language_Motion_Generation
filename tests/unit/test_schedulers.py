"""
tests.unit.test_schedulers
==========================
Unit tests for ``src.training.schedulers.build_scheduler``.
"""
from __future__ import annotations

import pytest
import torch
from torch.optim import SGD

from src.utils.config import TrainingConfig
from src.training.schedulers import build_scheduler


def _make_config(**kwargs) -> TrainingConfig:
    defaults = dict(
        learning_rate=1e-3,
        min_learning_rate=1e-5,
        warmup_steps=10,
    )
    defaults.update(kwargs)
    return TrainingConfig(**defaults)


class TestBuildScheduler:
    def test_instantiates(self):
        dummy_model = torch.nn.Linear(10, 10)
        optimizer = SGD(dummy_model.parameters(), lr=1e-3)
        cfg = _make_config()

        scheduler = build_scheduler(optimizer, cfg, total_steps=100)
        assert scheduler is not None

    def test_warmup_phase(self):
        dummy_model = torch.nn.Linear(1, 1)
        optimizer = SGD(dummy_model.parameters(), lr=1.0) # start at 1.0 for easy testing
        cfg = _make_config(learning_rate=1.0, min_learning_rate=0.0, warmup_steps=10)

        scheduler = build_scheduler(optimizer, cfg, total_steps=100)

        # Step 0: lr = 0
        assert scheduler.get_last_lr()[0] == pytest.approx(0.0)

        # Step 5: halfway through warmup, lr = 0.5
        for _ in range(5):
            optimizer.step()
            scheduler.step()

        assert scheduler.get_last_lr()[0] == pytest.approx(0.5)

    def test_cosine_decay_phase(self):
        dummy_model = torch.nn.Linear(1, 1)
        optimizer = SGD(dummy_model.parameters(), lr=1.0)
        cfg = _make_config(learning_rate=1.0, min_learning_rate=0.0, warmup_steps=0)

        scheduler = build_scheduler(optimizer, cfg, total_steps=100)

        # Step 0: lr = 1.0 (no warmup)
        assert scheduler.get_last_lr()[0] == pytest.approx(1.0)

        # Step 50: halfway through decay
        for _ in range(50):
            optimizer.step()
            scheduler.step()

        assert scheduler.get_last_lr()[0] == pytest.approx(0.5)

        # Step 100: end of decay
        for _ in range(50):
            optimizer.step()
            scheduler.step()

        assert scheduler.get_last_lr()[0] == pytest.approx(0.0)

    def test_min_learning_rate_respected(self):
        dummy_model = torch.nn.Linear(1, 1)
        optimizer = SGD(dummy_model.parameters(), lr=1.0)
        # min lr is 0.1
        cfg = _make_config(learning_rate=1.0, min_learning_rate=0.1, warmup_steps=0)

        scheduler = build_scheduler(optimizer, cfg, total_steps=100)

        for _ in range(100):
            optimizer.step()
            scheduler.step()

        # Should decay down to exactly min_learning_rate (0.1)
        assert scheduler.get_last_lr()[0] == pytest.approx(0.1)
