"""
signmotionai.data.dataloader
==============================
Reusable ``DataLoader`` factories for SignMotionAI.

Responsibilities
----------------
- Build train / validation / test ``DataLoader`` instances from a
  ``MotionDataset``, entirely config-driven (batch size, shuffle,
  num_workers, pin_memory, drop_last all come from
  ``SignMotionConfig.data`` / ``SignMotionConfig.training`` — never
  hardcoded here).
- Split the training dataset into train/val subsets using the ratios in
  ``config.data`` (``train_split`` / ``val_split``), with a reproducible
  seed from ``config.project.seed``.
- Wire in the correct collate function automatically: token-bearing
  datasets use :func:`collate_motion_batch`; token-less (inference-only)
  datasets use :func:`collate_text_only_batch`.

Note on the test split
-----------------------
``config.data.test_split`` is the val/held-out-eval ratio carved out of
the *training* CSV (since it has ground-truth tokens). The separate
``test.csv`` file (inference-only, no tokens) is a different, disjoint
concept — it is loaded via :meth:`MotionDataset.from_config` with
``split="test"`` and served by :func:`build_test_dataloader`, not by
splitting the training data.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from src.data.collate import collate_motion_batch, collate_text_only_batch
from src.data.dataset import MotionDataset
from src.utils.config import SignMotionConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


class DataLoaderError(Exception):
    """Raised for unrecoverable DataLoader construction failures."""


# ---------------------------------------------------------------------------
# Train / Val Split
# ---------------------------------------------------------------------------


def split_train_val(
    dataset: MotionDataset, config: SignMotionConfig
) -> Tuple[Subset, Subset]:
    """
    Split a token-bearing ``MotionDataset`` into train/val subsets.

    Uses ``config.data.train_split`` and ``config.data.val_split``
    (renormalized to sum to 1, since ``test_split`` here refers to the
    held-out portion of the *training* CSV, not the separate inference
    ``test.csv`` file) with ``config.project.seed`` for reproducibility.

    Parameters
    ----------
    dataset : MotionDataset
        Full training dataset (must carry tokens — see
        ``dataset.has_tokens``).
    config : SignMotionConfig

    Returns
    -------
    Tuple[Subset, Subset]
        ``(train_subset, val_subset)``.

    Raises
    ------
    DataLoaderError
        If ``dataset`` does not carry tokens (nothing meaningful to
        split for training purposes).
    """
    if not dataset.has_tokens:
        raise DataLoaderError(
            "split_train_val requires a token-bearing dataset (e.g. the "
            "processed train split). Got a token-less dataset."
        )

    data_cfg = config.data
    val_fraction = data_cfg.val_split / (data_cfg.train_split + data_cfg.val_split)

    indices = list(range(len(dataset)))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_fraction,
        random_state=config.project.seed,
        shuffle=True,
    )
    logger.info(
        "Split dataset of %d samples into train=%d / val=%d (val_fraction=%.3f, seed=%d)",
        len(dataset),
        len(train_indices),
        len(val_indices),
        val_fraction,
        config.project.seed,
    )
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


# ---------------------------------------------------------------------------
# DataLoader Factories
# ---------------------------------------------------------------------------


def resolve_effective_max_seq_len(config: SignMotionConfig) -> int:
    """
    Resolve the effective motion token sequence limit from config.

    Returns ``min(config.data.max_token_length, config.model.generator.max_seq_length)``
    so batches never exceed the generator's positional encoding capacity while
    honoring any tighter data cap. Logs a warning when the two values differ.
    """
    data_max = config.data.max_token_length
    gen_max = config.model.generator.max_seq_length
    effective = min(data_max, gen_max)
    if data_max != gen_max:
        logger.warning(
            "Config sequence-length mismatch: data.max_token_length=%d vs "
            "model.generator.max_seq_length=%d; enforcing effective limit %d.",
            data_max,
            gen_max,
            effective,
        )
    return effective


def _common_loader_kwargs(config: SignMotionConfig, shuffle: bool, drop_last: bool) -> dict:
    """Shared DataLoader kwargs sourced from configuration (no hardcoding)."""
    data_cfg = config.data
    kwargs = dict(
        batch_size=config.training.batch_size,
        shuffle=shuffle,
        num_workers=data_cfg.num_workers,
        pin_memory=data_cfg.pin_memory,
        drop_last=drop_last,
    )
    # prefetch_factor is only valid when num_workers > 0 (torch raises otherwise)
    if data_cfg.num_workers > 0:
        kwargs["prefetch_factor"] = data_cfg.prefetch_factor
    return kwargs


def build_train_dataloader(
    config: SignMotionConfig,
    dataset: Optional[MotionDataset] = None,
) -> DataLoader:
    """
    Build the training ``DataLoader`` (shuffled, drops the last partial batch).

    The collate function is configured with
    ``max_seq_len = config.model.generator.max_seq_length`` so any sequence
    longer than the generator's positional encoding table is truncated before
    it reaches the model.  This is the deliberate strategy for the 41 training
    samples whose sequence length exceeds 512 (see ``collate.py`` module
    docstring for full rationale).

    Parameters
    ----------
    config : SignMotionConfig
    dataset : Optional[MotionDataset]
        Pre-constructed dataset (e.g. a ``Subset`` from
        :func:`split_train_val`). If ``None``, loads the full train split
        via ``MotionDataset.from_config(config, split="train")`` — callers
        that want a train/val split should call :func:`split_train_val`
        and pass the resulting subset here instead.
    """
    ds = dataset if dataset is not None else MotionDataset.from_config(config, split="train")
    max_seq = resolve_effective_max_seq_len(config)
    _collate_fn = functools.partial(collate_motion_batch, max_seq_len=max_seq)
    return DataLoader(
        ds,
        collate_fn=_collate_fn,
        **_common_loader_kwargs(config, shuffle=True, drop_last=True),
    )


def build_val_dataloader(
    config: SignMotionConfig,
    dataset: Optional[MotionDataset] = None,
) -> DataLoader:
    """
    Build the validation ``DataLoader`` (not shuffled, keeps the last
    partial batch so no validation samples are silently dropped).

    Like ``build_train_dataloader``, sequences are capped at
    ``config.model.generator.max_seq_length`` tokens to prevent
    positional-encoding shape errors.
    """
    ds = dataset if dataset is not None else MotionDataset.from_config(config, split="train")
    max_seq = resolve_effective_max_seq_len(config)
    _collate_fn = functools.partial(collate_motion_batch, max_seq_len=max_seq)
    return DataLoader(
        ds,
        collate_fn=_collate_fn,
        **_common_loader_kwargs(config, shuffle=False, drop_last=False),
    )


def build_test_dataloader(config: SignMotionConfig) -> DataLoader:
    """
    Build the (inference-only) test ``DataLoader`` from ``test.csv``.

    Automatically selects the correct collate function based on whether
    the processed test split happens to carry ground-truth tokens (a rare
    evaluation-with-ground-truth variant) or is genuinely token-less
    (the standard Motion-S ``test.csv`` case).
    """
    ds = MotionDataset.from_config(config, split="test")
    collate_fn = collate_motion_batch if ds.has_tokens else collate_text_only_batch
    return DataLoader(
        ds,
        collate_fn=collate_fn,
        **_common_loader_kwargs(config, shuffle=False, drop_last=False),
    )