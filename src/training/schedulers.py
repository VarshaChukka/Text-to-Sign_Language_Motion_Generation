"""
signmotionai.training.schedulers
================================
Learning rate schedulers for model training.

Provides configuration-driven factory methods to instantiate schedulers
such as Linear Warmup with Cosine Decay.
"""

from __future__ import annotations

import math
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from src.utils.config import TrainingConfig


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
    last_epoch: int = -1
) -> LambdaLR:
    """
    Create a schedule with a learning rate that decreases following the values
    of the cosine function between the initial lr set in the optimizer to a
    minimum ratio, after a warmup period during which it increases linearly.

    Parameters
    ----------
    optimizer : Optimizer
        The optimizer for which to schedule the learning rate.
    num_warmup_steps : int
        The number of steps for the warmup phase.
    num_training_steps : int
        The total number of training steps.
    min_lr_ratio : float
        The ratio of minimum learning rate to the initial learning rate.
    last_epoch : int
        The index of the last epoch when resuming training.

    Returns
    -------
    LambdaLR
        The learning rate scheduler.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, num_warmup_steps))

        # Cosine decay
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))

        # Scale between min_lr_ratio and 1.0
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def build_scheduler(
    optimizer: Optimizer,
    config: TrainingConfig,
    total_steps: int,
    last_epoch: int = -1
) -> LambdaLR:
    """
    Factory function to build the configured learning rate scheduler.

    Currently implements Linear Warmup with Cosine Decay as the default.

    Parameters
    ----------
    optimizer : Optimizer
        The optimizer to attach the scheduler to.
    config : TrainingConfig
        The training configuration specifying warmup steps and learning rates.
    total_steps : int
        The total number of training iterations.
    last_epoch : int, default=-1
        For resuming training from a specific step.

    Returns
    -------
    LambdaLR
        Configured PyTorch scheduler.
    """
    min_lr_ratio = config.min_learning_rate / config.learning_rate if config.learning_rate > 0 else 0.0

    return get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=min_lr_ratio,
        last_epoch=last_epoch
    )
