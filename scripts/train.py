"""
scripts.train
=============
Main training entrypoint for the SignMotionAI Generator.

Bootstraps the dataset, models (Generator, Codec, Decoder), and trainer,
then executes the training loop.
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.utils.config import ConfigLoader
from src.utils.logging import setup_logging, get_logger
from src.data.dataset import MotionDataset
from src.data.collate import collate_motion_batch
from src.models.generator.model import SignMotionGenerator
from src.models.motion_codec.codebook import MotionCodec
from src.models.motion_decoder.mlp_decoder import MLPMotionDecoder
from src.training.trainer import Trainer

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train SignMotionAI")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (optional)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Load config
    if args.config:
        config = ConfigLoader.load(Path(args.config))
    else:
        config = ConfigLoader.load()

    setup_logging(
    level=config.logging.level,
    log_dir=config.logging.log_dir,
    log_filename=config.logging.log_filename,
    json_format=config.logging.json_format,
    console=config.logging.console,
    max_bytes=config.logging.max_bytes,
    backup_count=config.logging.backup_count,
)
    logger.info("Initializing SignMotionAI Training Pipeline")

    # 2. Setup Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    # 3. Create Datasets & DataLoaders

    logger.info("Loading training dataset...")
    train_dataset = MotionDataset.from_config(
        config=config,
        split="train",
    )

    logger.info("Splitting training dataset into train/val...")
    from src.data.dataloader import split_train_val
    train_subset, val_subset = split_train_val(train_dataset, config)

    # --- SMOKE TEST OVERRIDE: remove once 4.3B is confirmed working ---
    # from torch.utils.data import Subset
    # config.training.batch_size = 2
    # config.training.num_epochs = 1
    # train_subset = Subset(train_subset, list(range(min(8, len(train_subset)))))
    # val_subset = Subset(val_subset, list(range(min(4, len(val_subset)))))
    # -------------------------------------------------------------------

    train_loader = DataLoader(
        train_subset,
        batch_size=config.training.batch_size,
        shuffle=True,
        collate_fn=collate_motion_batch,
        num_workers=0,
        drop_last=True
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=config.training.batch_size,
        shuffle=False,
        collate_fn=collate_motion_batch,
        num_workers=0
    )

    # 4. Initialize Models (Phase 4.1, 4.2)
    logger.info("Building Generator, Codec, and Decoder...")
    generator = SignMotionGenerator.from_config(config)
    codec = MotionCodec(config.model.motion_codec)
    decoder = MLPMotionDecoder(config.model.motion_decoder)

    # 5. Build Trainer (Phase 4.3)
    logger.info("Initializing Trainer...")
    trainer = Trainer(
        config=config,
        generator=generator,
        codec=codec,
        decoder=decoder,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device
    )

    # 6. Start Training
    try:
        trainer.train()
        logger.info("Training complete.")
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user.")
        trainer.save_checkpoint("interrupted.pt")
        sys.exit(130)
    except Exception as e:
        logger.exception(f"Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
