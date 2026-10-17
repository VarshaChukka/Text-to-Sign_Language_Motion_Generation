"""
signmotionai.data.dataset
===========================
PyTorch ``Dataset`` implementation for preprocessed SignMotionAI data.

Responsibilities
----------------
- Load processed metadata/records produced by :mod:`src.data.preprocessor`
  (``data/processed/{train,test}_processed.jsonl``).
- Reconstruct the canonical :class:`src.types.MotionSample` for records
  that carry RVQ tokens (train / evaluation-with-ground-truth splits).
- For token-less records (inference-only splits, e.g. ``test.csv``),
  expose the raw sentence/gloss without attempting to build a
  ``MotionSample`` (which requires tokens by design).
- Resolve — but not eagerly load — auxiliary raw files (``Train_bvh/*.bvh``,
  ``Motion-Features/*.npy``) per sample, since these are large binary
  assets not needed for every downstream task (e.g. the generator training
  loop only needs tokens, not raw motion features).
- Never write to, or otherwise mutate, ``data/raw/`` or ``data/processed/``.

This module intentionally does NOT depend on the preprocessor at runtime —
it only reads the *output* of preprocessing (the JSONL files), so it can
be reused standalone by training, evaluation, and inference code without
re-running preprocessing each time.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from torch.utils.data import Dataset

from src.constants import BVH_EXTENSION, MOTION_FEATURES_EXTENSION
from src.types import MotionSample
from src.utils.config import SignMotionConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DatasetError(Exception):
    """Raised for unrecoverable dataset construction/loading failures."""


# ---------------------------------------------------------------------------
# Item Type
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MotionDatasetItem:
    """
    A single item returned by :class:`MotionDataset`.

    Attributes
    ----------
    sample_id : str
        Row identifier, also used to resolve auxiliary raw files.
    sentence : str
        Natural language input sentence.
    gloss : str
        Sign language gloss sequence.
    motion_sample : Optional[MotionSample]
        The canonical token-bearing sample. ``None`` for inference-only
        records that have no RVQ tokens (e.g. from ``test.csv``).
    bvh_path : Optional[Path]
        Resolved path to the raw ``.bvh`` file, if auxiliary-file
        resolution was requested. Not guaranteed to exist on disk —
        check ``bvh_available``.
    bvh_available : bool
        True if ``bvh_path`` was resolved AND the file exists on disk.
    motion_features_path : Optional[Path]
        Resolved path to the raw ``.npy`` SMPL-X feature file, if
        auxiliary-file resolution was requested. Not guaranteed to exist —
        check ``motion_features_available``.
    motion_features_available : bool
        True if ``motion_features_path`` was resolved AND the file exists.
    """

    sample_id: str
    sentence: str
    gloss: str
    motion_sample: Optional[MotionSample]
    bvh_path: Optional[Path] = None
    bvh_available: bool = False
    motion_features_path: Optional[Path] = None
    motion_features_available: bool = False

    @property
    def has_tokens(self) -> bool:
        """True if this item carries RVQ motion tokens."""
        return self.motion_sample is not None


def load_motion_features_array(path: Path) -> np.ndarray:
    """
    Lazily load a raw SMPL-X motion feature array from disk.

    This is a free function (not a ``MotionDatasetItem`` method) so that
    loading the actual array data is always an explicit, visible call —
    ``MotionDataset.__getitem__`` never loads it implicitly, keeping
    dataset iteration cheap for tasks (e.g. token-only training) that
    don't need raw motion features at all.

    Parameters
    ----------
    path : Path
        Path to a ``.npy`` file, typically ``item.motion_features_path``.

    Returns
    -------
    np.ndarray

    Raises
    ------
    DatasetError
        If the file does not exist or cannot be loaded.
    """
    if not path.exists():
        raise DatasetError(f"Motion-Features file not found: {path}")
    try:
        return np.load(path)
    except (OSError, ValueError) as exc:
        raise DatasetError(f"Failed to load motion features from {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# JSONL Loading
# ---------------------------------------------------------------------------


def _load_processed_jsonl(path: Path) -> List[Dict[str, Any]]:
    """
    Read a ``*_processed.jsonl`` file produced by
    :class:`src.data.preprocessor.Preprocessor` into a list of dicts.

    Parameters
    ----------
    path : Path
        Path to the processed JSONL file.

    Raises
    ------
    DatasetError
        If the file does not exist or contains invalid JSON.
    """
    if not path.exists():
        raise DatasetError(
            f"Processed dataset file not found: {path}. "
            f"Run src.data.preprocessor.Preprocessor.run() first."
        )

    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"Invalid JSON at {path}:{line_num}: {exc}"
                ) from exc
    return records


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class MotionDataset(Dataset):
    """
    PyTorch ``Dataset`` over preprocessed SignMotionAI records.

    Records are loaded eagerly from the (small, text-only) processed
    JSONL file at construction time — this is standard practice for
    tabular/text data and is what makes ``__len__`` cheap. Large binary
    assets (raw motion features, BVH files) are resolved as *paths only*
    and loaded lazily via :func:`load_motion_features_array`, never
    inside ``__getitem__``.

    Parameters
    ----------
    processed_path : Path
        Path to a ``*_processed.jsonl`` file.
    config : SignMotionConfig
        Project configuration, used to resolve auxiliary raw file paths
        (``config.data.bvh_dir_path`` / ``motion_features_dir_path``).
    resolve_auxiliary_files : bool
        If True, compute (but do not load) ``bvh_path`` and
        ``motion_features_path`` for every item, including an existence
        check. Defaults to False since most training code only needs
        tokens and this check adds a per-item ``Path.exists()`` stat call.

    Examples
    --------
    >>> from src.utils.config import ConfigLoader
    >>> config = ConfigLoader.load()
    >>> dataset = MotionDataset.from_config(config, split="train")
    >>> len(dataset)
    12464
    >>> item = dataset[0]
    >>> item.motion_sample.sequence_length
    108
    """

    def __init__(
        self,
        processed_path: Path,
        config: SignMotionConfig,
        resolve_auxiliary_files: bool = False,
    ) -> None:
        self._config = config
        self._resolve_auxiliary_files = resolve_auxiliary_files
        self._records = _load_processed_jsonl(processed_path)
        logger.info("Loaded %d records from %s", len(self._records), processed_path)

    # -- Construction ---------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config: SignMotionConfig,
        split: str,
        resolve_auxiliary_files: bool = False,
    ) -> "MotionDataset":
        """
        Construct a dataset for a named split, resolving the processed
        file path from configuration rather than a hardcoded path.

        Parameters
        ----------
        config : SignMotionConfig
        split : str
            ``"train"`` or ``"test"``.
        resolve_auxiliary_files : bool
            See class docstring.
        """
        if split not in ("train", "test"):
            raise DatasetError(f"split must be 'train' or 'test'. Got {split!r}.")
        path = (
            config.data.processed_train_path
            if split == "train"
            else config.data.processed_test_path
        )
        return cls(path, config, resolve_auxiliary_files=resolve_auxiliary_files)

    # -- torch.utils.data.Dataset protocol -------------------------------

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> MotionDatasetItem:
        record = self._records[index]
        sample_id = record["sample_id"]

        motion_sample: Optional[MotionSample] = None
        if record.get("base_tokens") is not None:
            motion_sample = MotionSample.from_lists(
                sentence=record["sentence"],
                gloss=record["gloss"],
                base_tokens=record["base_tokens"],
                residual_tokens=record["residual_tokens"],
                sample_id=sample_id,
            )

        bvh_path: Optional[Path] = None
        bvh_available = False
        motion_features_path: Optional[Path] = None
        motion_features_available = False

        if self._resolve_auxiliary_files and sample_id is not None:
            bvh_path = self._config.data.bvh_dir_path / f"{sample_id}{BVH_EXTENSION}"
            bvh_available = bvh_path.exists()
            motion_features_path = (
                self._config.data.motion_features_dir_path
                / f"{sample_id}{MOTION_FEATURES_EXTENSION}"
            )
            motion_features_available = motion_features_path.exists()

        return MotionDatasetItem(
            sample_id=sample_id,
            sentence=record["sentence"],
            gloss=record["gloss"],
            motion_sample=motion_sample,
            bvh_path=bvh_path,
            bvh_available=bvh_available,
            motion_features_path=motion_features_path,
            motion_features_available=motion_features_available,
        )

    # -- Convenience ------------------------------------------------------

    @property
    def has_tokens(self) -> bool:
        """True if every record in this dataset carries RVQ tokens."""
        return len(self._records) > 0 and all(
            r.get("base_tokens") is not None for r in self._records
        )