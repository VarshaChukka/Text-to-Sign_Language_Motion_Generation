"""
scripts/preprocess.py
-----------------------
Run the Phase 3 preprocessing pipeline against data/raw/, producing
data/processed/{train,test}_processed.jsonl + preprocessing_metadata.json.

Usage:
    python -m scripts.preprocess
    python -m scripts.preprocess --split train   # only one split
"""

from __future__ import annotations

import argparse
import json

from src.utils.config import ConfigLoader
from src.utils.logging import get_logger, setup_logging
from src.data.preprocessor import Preprocessor

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SignMotionAI data preprocessing.")
    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="both",
        help="Which split to preprocess (default: both).",
    )
    args = parser.parse_args()

    setup_logging()
    config = ConfigLoader.load()

    splits = ["train", "test"] if args.split == "both" else [args.split]
    for split in splits:
        logger.info("Preprocessing split: %s", split)
        manifest = Preprocessor(config).run(split=split)
        logger.info(
            "Split '%s': kept=%d dropped=%d (reasons: %s)",
            split,
            manifest.num_kept,
            manifest.num_dropped,
            json.dumps(manifest.dropped_reasons),
        )

    logger.info("Preprocessing complete. Output written to %s", config.data.processed_dir_path)


if __name__ == "__main__":
    main()