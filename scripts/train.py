"""
scripts.train
=============
Main generator-only training entrypoint for SignMotionAI.

Trains ``SignMotionGenerator`` (frozen Flan-T5 text encoder + 6-layer RVQ
autoregressive decoder) using ``build_train_dataloader`` /
``build_val_dataloader`` with explicit sequence-length capping (512),
atomic versioned checkpointing, resume validation, and a built-in smoke-test
mode.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is importable when invoked as `python scripts/train.py` (e.g. in Colab).
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataloader import (
    build_train_dataloader,
    build_val_dataloader,
    resolve_effective_max_seq_len,
    split_train_val,
)
from src.data.dataset import MotionDataset
from src.models.generator.model import SignMotionGenerator
from src.training.trainer import CheckpointCompatibilityError, Trainer
from src.utils.config import ConfigLoader, SignMotionConfig
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SignMotionGenerator (text -> 6-layer RVQ motion tokens)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to primary YAML config file (defaults to configs/base.yaml)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a compatible v2 checkpoint (e.g. latest.pt) to resume training.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional dedicated run subdirectory name under checkpoint_dir/runs/.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cpu", "cuda", "mps"],
        help="Override configured compute device.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override physical batch size.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Override maximum number of training epochs.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run end-to-end verification on a small real subset (including ~512-token samples) without touching production checkpoints.",
    )
    parser.add_argument(
        "--smoke-samples",
        type=int,
        default=8,
        help="Number of training samples to use in --smoke-test mode (default: 8).",
    )
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible splits and training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_setting: str) -> torch.device:
    """Resolve explicit or 'auto' device preference into a torch.device."""
    if device_setting == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device_setting == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Configured device='cuda', but CUDA is not available in this runtime."
        )
    if device_setting == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "Configured device='mps', but MPS is not available in this runtime."
        )
    return torch.device(device_setting)


def resolve_run_dir(
    config: SignMotionConfig,
    run_name: Optional[str] = None,
    resume_path: Optional[str] = None,
) -> Path:
    """
    Create or resolve an isolated run directory under ``config.paths.checkpoint_dir``.

    Legacy root files (e.g. ``checkpoints/best.pt`` and ``checkpoints/interrupted.pt``)
    are never overwritten or auto-resumed.
    """
    if resume_path is not None and run_name is None:
        return Path(resume_path).resolve().parent

    base_dir = Path(config.paths.checkpoint_dir)
    resolved_name = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = base_dir / "runs" / resolved_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _subset_with_long_sequence(
    subset: Subset,
    target_count: int,
    max_seq_len: int,
) -> Subset:
    """
    Select ``target_count`` indices from ``subset``, guaranteeing inclusion of
    at least one sequence near or above ``max_seq_len`` when present.
    """
    n = len(subset)
    if n == 0:
        return subset
    target_count = min(max(1, target_count), n)

    base_dataset = subset.dataset
    subset_indices = list(subset.indices)

    lengths: List[Tuple[int, int]] = []
    for pos, ds_idx in enumerate(subset_indices):
        item = base_dataset[ds_idx]
        seq_len = (
            item.motion_sample.sequence_length
            if item.motion_sample is not None
            else 0
        )
        lengths.append((pos, seq_len))

    # Pick the longest sample (ideally >= max_seq_len) plus diverse shorter samples.
    lengths_sorted = sorted(lengths, key=lambda pair: pair[1], reverse=True)
    selected_positions: List[int] = [lengths_sorted[0][0]]

    # Add a second long sample near max_seq_len if available, then fill from start.
    for pos, seq_len in lengths_sorted[1:]:
        if len(selected_positions) >= target_count:
            break
        if seq_len >= max_seq_len // 2 and pos not in selected_positions:
            selected_positions.append(pos)
            break

    for pos in range(n):
        if len(selected_positions) >= target_count:
            break
        if pos not in selected_positions:
            selected_positions.append(pos)

    chosen_dataset_indices = [subset_indices[pos] for pos in selected_positions]
    return Subset(base_dataset, chosen_dataset_indices)


def build_dataloaders(
    config: SignMotionConfig,
    smoke_test: bool = False,
    smoke_samples: int = 8,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """
    Load the processed train split, perform reproducible train/val splitting,
    and construct DataLoaders via ``build_train_dataloader`` / ``build_val_dataloader``.
    """
    train_dataset = MotionDataset.from_config(config=config, split="train")
    train_subset, val_subset = split_train_val(train_dataset, config)
    effective_max_seq = resolve_effective_max_seq_len(config)

    if smoke_test:
        train_subset = _subset_with_long_sequence(
            train_subset,
            target_count=max(2, smoke_samples),
            max_seq_len=effective_max_seq,
        )
        val_subset = _subset_with_long_sequence(
            val_subset,
            target_count=max(1, smoke_samples // 2),
            max_seq_len=effective_max_seq,
        )
        # Ensure smoke subset works cleanly even if batch_size > subset size
        if len(train_subset) < config.training.batch_size:
            config.training.batch_size = len(train_subset)

    train_loader = build_train_dataloader(config, dataset=train_subset)
    val_loader = build_val_dataloader(config, dataset=val_subset)

    meta = {
        "total_train_split_samples": len(train_dataset),
        "train_samples": len(train_subset),
        "val_samples": len(val_subset),
        "effective_max_seq_len": effective_max_seq,
    }
    return train_loader, val_loader, meta


def _log_startup_summary(
    config: SignMotionConfig,
    device: torch.device,
    run_dir: Path,
    meta: Dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    generator: SignMotionGenerator,
    resume_path: Optional[str],
) -> None:
    accum = max(1, int(config.training.accumulate_grad_batches))
    eff_batch = config.training.batch_size * accum
    steps_per_epoch = math.ceil(len(train_loader) / accum) if len(train_loader) > 0 else 0
    total_steps = steps_per_epoch * config.training.num_epochs

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        device_desc = f"{device} ({gpu_name}, {vram_gb:.2f} GB VRAM)"
    else:
        device_desc = str(device)

    total_params = generator.num_parameters(trainable_only=False)
    trainable_params = generator.num_parameters(trainable_only=True)
    enc_trainable = generator.text_encoder.num_parameters(trainable_only=True)

    logger.info("=== SignMotionAI Generator-Only Training Configuration ===")
    logger.info("Device                  : %s", device_desc)
    logger.info("Mixed precision (CUDA)  : %s", "FP16 + GradScaler" if device.type == "cuda" else "disabled (CPU/MPS FP32)")
    logger.info("Dataset (train split)   : %d valid samples", meta["total_train_split_samples"])
    logger.info("Train / Val subsets     : %d / %d (independent test.csv NOT used for val)", meta["train_samples"], meta["val_samples"])
    logger.info("Train / Val batches     : %d / %d", len(train_loader), len(val_loader))
    logger.info("Physical batch size     : %d", config.training.batch_size)
    logger.info("Grad accumulation steps : %d (effective batch size=%d)", accum, eff_batch)
    logger.info("Optimizer steps         : %d/epoch | %d total | %d warmup", steps_per_epoch, total_steps, config.training.warmup_steps)
    logger.info("Sequence limits         : text<=%d | data.max_token_length=%d | generator.max_seq_length=%d | effective_motion_max_seq=%d",
                config.data.max_sentence_length, config.data.max_token_length, config.model.generator.max_seq_length, meta["effective_max_seq_len"])
    logger.info("Generator params        : trainable=%s | total=%s | encoder_trainable=%d", f"{trainable_params:,}", f"{total_params:,}", enc_trainable)
    logger.info("Excluded modules        : MotionCodec and MLPMotionDecoder (not trained/loaded)")
    logger.info("Checkpoint run dir      : %s", run_dir)
    logger.info("Resume checkpoint       : %s", resume_path or "None (fresh run)")


def run_smoke_test(
    config: SignMotionConfig,
    device: torch.device,
    smoke_samples: int = 8,
) -> None:
    """
    Execute a comprehensive end-to-end smoke test on a small real subset
    (including sequences near/at 512 tokens) in an isolated temp directory.
    """
    config.training.num_epochs = 1
    config.training.warmup_steps = min(config.training.warmup_steps, 2)
    config.training.save_every_n_epochs = 1
    config.data.num_workers = 0  # deterministic & fast in smoke test

    train_loader, val_loader, meta = build_dataloaders(
        config, smoke_test=True, smoke_samples=smoke_samples
    )

    with tempfile.TemporaryDirectory(prefix="signmotion_smoke_") as tmp_dir:
        run_dir = Path(tmp_dir)
        generator = SignMotionGenerator.from_config(config)
        _log_startup_summary(
            config=config,
            device=device,
            run_dir=run_dir,
            meta=meta,
            train_loader=train_loader,
            val_loader=val_loader,
            generator=generator,
            resume_path=None,
        )

        trainer = Trainer(
            config=config,
            generator=generator,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            run_dir=run_dir,
        )

        # Verify frozen encoder invariant even after generator.train()
        trainer.generator.train()
        trainer._enforce_frozen_encoder()
        assert not trainer.generator.text_encoder.training, (
            "Frozen text_encoder must remain in eval mode during generator.train()."
        )
        assert all(
            not p.requires_grad for p in trainer.generator.text_encoder.parameters()
        ), "Frozen text_encoder parameters must have requires_grad=False."

        # Probe the longest batch explicitly (guaranteed to include the >=512 sample)
        probe_batch = max(list(train_loader), key=lambda b: b.tokens.size(2))
        assert probe_batch.tokens.shape[1] == 6
        assert probe_batch.tokens.shape[2] <= meta["effective_max_seq_len"]
        logger.info("Smoke-test probe batch selected: batch_size=%d, seq_len=%d",
                    probe_batch.tokens.size(0), probe_batch.tokens.size(2))

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        encoded_text = trainer.tokenizer(
            probe_batch.sentences,
            padding=True,
            truncation=True,
            max_length=config.data.max_sentence_length,
            return_tensors="pt",
        )
        input_ids = encoded_text["input_ids"].to(device)
        attention_mask = encoded_text["attention_mask"].to(device)
        target_tokens = probe_batch.tokens.to(device)

        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=trainer._use_cuda_amp(),
        ):
            gen_out = trainer.generator(input_ids, attention_mask, target_tokens)
            probe_loss, _ = trainer.loss_fn(gen_out.logits, target_tokens)

        assert len(gen_out.logits) == 6
        for i, layer_logits in enumerate(gen_out.logits):
            assert layer_logits.shape == (
                target_tokens.size(0),
                target_tokens.size(2),
                config.model.generator.token_vocab_size,
            ), f"Layer {i} logits shape mismatch: {layer_logits.shape}"
        assert torch.isfinite(probe_loss), f"Smoke-test probe loss not finite: {probe_loss}"

        if trainer.scaler is not None:
            trainer.scaler.scale(probe_loss).backward()
        else:
            probe_loss.backward()

        nonzero_grads = sum(
            1
            for p in trainer.trainable_params
            if p.grad is not None and p.grad.abs().sum().item() > 0.0
        )
        assert nonzero_grads > 0, "Expected non-zero gradients on trainable generator parameters."
        assert all(
            p.grad is None for p in trainer.generator.text_encoder.parameters()
        ), "Frozen text_encoder parameters must receive zero gradients."
        trainer.optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        probe_ms = (time.perf_counter() - t0) * 1000.0

        # Run full 1-epoch train + validate + checkpoint save
        trainer.train()
        assert trainer.global_step >= 1, (
            f"Expected >=1 successful optimizer update in smoke epoch; got {trainer.global_step}."
        )

        latest_ckpt = run_dir / "latest.pt"
        best_ckpt = run_dir / "best.pt"
        assert latest_ckpt.exists(), "Smoke test did not produce latest.pt"
        assert best_ckpt.exists(), "Smoke test did not produce best.pt"

        # Verify checkpoint load and 1 continuation epoch
        pre_resume_step = trainer.global_step
        config.training.num_epochs = 2
        generator_resume = SignMotionGenerator.from_config(config)
        resumed_trainer = Trainer(
            config=config,
            generator=generator_resume,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            run_dir=run_dir,
        )
        resumed_trainer.load_checkpoint(latest_ckpt)
        assert resumed_trainer.current_epoch == 1
        assert resumed_trainer.global_step == pre_resume_step
        resumed_trainer.train()
        assert resumed_trainer.current_epoch == 1
        assert resumed_trainer.global_step > pre_resume_step, (
            "Expected continuation optimizer update after resuming smoke-test checkpoint."
        )

        peak_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )
        logger.info("=== SMOKE TEST PASSED ===")
        logger.info(
            "Probe batch: seq_len=%d | loss=%.4f | nonzero_grad_tensors=%d/%d | time=%.1f ms | peak_vram=%.1f MB",
            target_tokens.size(2),
            probe_loss.item(),
            nonzero_grads,
            len(trainer.trainable_params),
            probe_ms,
            peak_mb,
        )
        logger.info(
            "Final resumed global_step=%d | train_loss=%.4f | val_loss=%.4f",
            resumed_trainer.global_step,
            resumed_trainer.last_train_metrics.get("loss_total", float("nan")),
            resumed_trainer.last_val_metrics.get("loss_total", float("nan")),
        )


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    config = ConfigLoader.load(Path(args.config)) if args.config else ConfigLoader.load()
    if args.device is not None:
        config.project.device = args.device
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.max_epochs is not None:
        config.training.num_epochs = args.max_epochs

    setup_logging(
        level=config.logging.level,
        log_dir=config.logging.log_dir,
        log_filename=config.logging.log_filename,
        json_format=config.logging.json_format,
        console=config.logging.console,
        max_bytes=config.logging.max_bytes,
        backup_count=config.logging.backup_count,
    )
    logger.info("Initializing SignMotionAI Generator-Only Training Pipeline")

    set_seed(config.project.seed)
    device = resolve_device(config.project.device)

    if args.smoke_test:
        try:
            run_smoke_test(config=config, device=device, smoke_samples=args.smoke_samples)
            return
        except Exception as exc:
            logger.exception("Smoke test failed: %s", exc)
            sys.exit(1)

    train_loader, val_loader, meta = build_dataloaders(config, smoke_test=False)
    run_dir = resolve_run_dir(config, run_name=args.run_name, resume_path=args.resume)

    generator = SignMotionGenerator.from_config(config)
    _log_startup_summary(
        config=config,
        device=device,
        run_dir=run_dir,
        meta=meta,
        train_loader=train_loader,
        val_loader=val_loader,
        generator=generator,
        resume_path=args.resume,
    )

    trainer = Trainer(
        config=config,
        generator=generator,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        run_dir=run_dir,
    )

    if args.resume:
        try:
            trainer.load_checkpoint(args.resume)
        except CheckpointCompatibilityError as exc:
            logger.error("Cannot resume training: %s", exc)
            sys.exit(2)

    try:
        trainer.train()
        logger.info("Training complete. Best val_loss=%.4f | Run dir=%s", trainer.best_val_loss, run_dir)
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user; saving mid-epoch checkpoint.")
        trainer.save_checkpoint("interrupted.pt", completed_epoch=False)
        sys.exit(130)
    except Exception as exc:
        logger.exception("Training failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
