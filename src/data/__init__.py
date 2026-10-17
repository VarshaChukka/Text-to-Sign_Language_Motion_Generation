"""
signmotionai.data
=================
Data pipeline for SignMotionAI.

Phase 3 status: COMPLETE.

Modules
-------
validators.py   — Reusable, non-raising validation utilities (schema,
                   token range/shape, file existence, dataset-level checks).
preprocessor.py — Loads raw CSVs, parses RVQ tokens, cleans text, validates
                   and drops malformed rows, dynamically skips samples with
                   missing Motion-Features files, writes data/processed/.
dataset.py      — MotionDataset (torch.utils.data.Dataset) over processed
                   records; lazy resolution/loading of auxiliary raw files
                   (.bvh / .npy).
collate.py      — collate_motion_batch / collate_text_only_batch: dynamic
                   padding, attention masks, batch construction.
dataloader.py   — DataLoader factories (train / val / test) plus the
                   train/val split utility, fully config-driven.
statistics.py   — DatasetStats computation and supporting utilities
                   (sequence-length, token-value, vocabulary stats).

The raw dataset directory (``config.data.raw_dir``) is treated as
immutable by every module in this package: it is only ever read from.
All generated output is confined to ``config.data.processed_dir``.
"""

from src.data.collate import (
    CollateError,
    MotionBatch,
    TextOnlyBatch,
    collate_motion_batch,
    collate_text_only_batch,
)
from src.data.dataloader import (
    DataLoaderError,
    build_test_dataloader,
    build_train_dataloader,
    build_val_dataloader,
    split_train_val,
)
from src.data.dataset import (
    DatasetError,
    MotionDataset,
    MotionDatasetItem,
    load_motion_features_array,
)
from src.data.preprocessor import (
    Preprocessor,
    PreprocessingError,
    PreprocessingManifest,
    TextOnlyRecord,
)
from src.data.statistics import (
    SequenceLengthStats,
    StatisticsError,
    TokenValueStats,
    VocabularyStats,
    compute_avg_sentence_length,
    compute_dataset_stats,
    compute_sequence_length_stats,
    compute_token_value_stats,
    compute_vocabulary_stats,
)
from src.data.validators import ValidationIssue, ValidationResult

__all__ = [
    # collate
    "CollateError",
    "MotionBatch",
    "TextOnlyBatch",
    "collate_motion_batch",
    "collate_text_only_batch",
    # dataloader
    "DataLoaderError",
    "build_test_dataloader",
    "build_train_dataloader",
    "build_val_dataloader",
    "split_train_val",
    # dataset
    "DatasetError",
    "MotionDataset",
    "MotionDatasetItem",
    "load_motion_features_array",
    # preprocessor
    "Preprocessor",
    "PreprocessingError",
    "PreprocessingManifest",
    "TextOnlyRecord",
    # statistics
    "SequenceLengthStats",
    "StatisticsError",
    "TokenValueStats",
    "VocabularyStats",
    "compute_avg_sentence_length",
    "compute_dataset_stats",
    "compute_sequence_length_stats",
    "compute_token_value_stats",
    "compute_vocabulary_stats",
    # validators
    "ValidationIssue",
    "ValidationResult",
]