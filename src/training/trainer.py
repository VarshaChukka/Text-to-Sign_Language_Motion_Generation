"""
signmotionai.training.trainer
=============================
Generator-only training loop, optimization, AMP mixed precision, and
versioned atomic checkpointing for SignMotionAI.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import math
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.constants import TOKEN_EMBEDDING_VOCAB_SIZE
from src.models.generator.model import SignMotionGenerator
from src.training.losses import RVQCrossEntropyLoss
from src.training.schedulers import build_scheduler
from src.utils.config import SignMotionConfig
from src.utils.logging import get_logger

logger: logging.Logger = get_logger(__name__)

CHECKPOINT_FORMAT_VERSION: int = 2
CHECKPOINT_ARCHITECTURE: str = "signmotion_generator_only"


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint is corrupted, legacy, or incompatible."""


def _capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    rng: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": None,
    }
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    return rng


def _restore_rng_state(rng: Optional[Dict[str, Any]]) -> None:
    """Restore saved RNG states cleanly when present and device-compatible."""
    if not isinstance(rng, dict):
        return
    if rng.get("python") is not None:
        random.setstate(rng["python"])
    if rng.get("numpy") is not None:
        np.random.set_state(rng["numpy"])
    if rng.get("torch") is not None:
        torch_state = rng["torch"]
        if isinstance(torch_state, torch.Tensor):
            torch.set_rng_state(torch_state.cpu())
    cuda_states = rng.get("cuda")
    if cuda_states is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(
                [s.cpu() if isinstance(s, torch.Tensor) else s for s in cuda_states]
            )
        except Exception as exc:
            logger.warning("Could not restore CUDA RNG state: %s", exc)


class Trainer:
    """
    Handles generator-only training for SignMotionAI.

    Supervises ``SignMotionGenerator`` across all 6 RVQ layers using
    ``RVQCrossEntropyLoss`` while keeping the Flan-T5 ``TextEncoder`` frozen
    and in evaluation mode. ``MotionCodec`` and ``MLPMotionDecoder`` are
    explicitly excluded from optimization, forward passes, and checkpoints.
    """

    def __init__(
        self,
        config: SignMotionConfig,
        generator: SignMotionGenerator,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        tokenizer: Optional[Any] = None,
        run_dir: Optional[str | Path] = None,
        scaler: Optional[Any] = None,
        codec: Optional[Any] = None,
        decoder: Optional[Any] = None,
    ):
        self.config = config
        self.train_cfg = config.training
        self.device = device

        if codec is not None or decoder is not None:
            logger.warning(
                "MotionCodec and MLPMotionDecoder were passed to Trainer, but "
                "training is generator-only; they are excluded from the "
                "optimizer, forward/validation passes, and checkpoints."
            )

        self.generator = generator.to(self.device)
        self._enforce_frozen_encoder()

        self.train_loader = train_loader
        self.val_loader = val_loader

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model.text_encoder.name
            )

        self.loss_fn = RVQCrossEntropyLoss(
            ignore_index=config.model.motion_codec.pad_token_id,
            label_smoothing=self.train_cfg.label_smoothing,
        ).to(self.device)

        # Generator-only trainable parameters (excludes frozen encoder, codec, decoder).
        self.trainable_params: List[nn.Parameter] = [
            p for p in self.generator.parameters() if p.requires_grad
        ]

        self.optimizer = AdamW(
            self.trainable_params,
            lr=self.train_cfg.learning_rate,
            weight_decay=self.train_cfg.weight_decay,
        )

        accum_steps = max(1, int(self.train_cfg.accumulate_grad_batches))
        num_train_batches = len(self.train_loader)
        steps_per_epoch = (
            math.ceil(num_train_batches / accum_steps) if num_train_batches > 0 else 0
        )
        total_steps = self.train_cfg.num_epochs * steps_per_epoch
        self.total_scheduler_steps = total_steps

        self.scheduler = build_scheduler(
            optimizer=self.optimizer,
            config=self.train_cfg,
            total_steps=total_steps,
        )

        if scaler is not None:
            self.scaler = scaler
        elif self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda")
        else:
            self.scaler = None

        self.current_epoch: int = 0
        self.global_step: int = 0
        self.skipped_steps: int = 0
        self.non_finite_batches: int = 0
        self.best_val_loss: float = float("inf")
        self.epochs_without_improvement: int = 0
        self.resumed_from_interrupted_epoch: bool = False
        self._last_batch_idx: Optional[int] = None
        self._last_num_batches: Optional[int] = None

        self.last_train_metrics: Dict[str, Any] = {}
        self.last_val_metrics: Dict[str, Any] = {}
        self.history: List[Dict[str, Any]] = []

        self.checkpoint_dir = (
            Path(run_dir) if run_dir is not None else Path(config.paths.checkpoint_dir)
        )
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _enforce_frozen_encoder(self) -> None:
        """Keep frozen text_encoder non-trainable and in evaluation mode."""
        if not self.config.model.text_encoder.freeze:
            return
        text_encoder = getattr(self.generator, "text_encoder", None)
        if text_encoder is None:
            return
        for param in text_encoder.parameters():
            param.requires_grad = False
        text_encoder.eval()

    def _use_cuda_amp(self) -> bool:
        """Use T4-compatible FP16 autocast on CUDA when a scaler is configured."""
        return self.scaler is not None and self.device.type == "cuda"

    def train(self) -> None:
        """Main training loop across epochs."""
        logger.info("Starting generator-only training on %s", self.device)
        logger.info(
            "Epochs: %d (starting at %d) | Steps/epoch: %s | Total scheduled steps: %d | Run dir: %s",
            self.train_cfg.num_epochs,
            self.current_epoch + 1,
            math.ceil(len(self.train_loader) / max(1, int(self.train_cfg.accumulate_grad_batches)))
            if len(self.train_loader) > 0
            else 0,
            self.total_scheduler_steps,
            self.checkpoint_dir,
        )

        if len(self.train_loader) == 0:
            logger.warning("Training DataLoader is empty; aborting training loop.")
            return

        for epoch in range(self.current_epoch, self.train_cfg.num_epochs):
            self.current_epoch = epoch

            train_loss = self._train_epoch()
            val_loss = self.validate()
            current_lr = (
                self.scheduler.get_last_lr()[0]
                if self.scheduler.get_last_lr()
                else self.train_cfg.learning_rate
            )

            logger.info(
                "Epoch %d/%d - Train Loss: %.4f - Val Loss: %.4f - LR: %.6f - "
                "Global Step: %d - Skipped Steps: %d",
                epoch + 1,
                self.train_cfg.num_epochs,
                train_loss,
                val_loss,
                current_lr,
                self.global_step,
                self.skipped_steps,
            )

            is_best = math.isfinite(val_loss) and (
                val_loss < (self.best_val_loss - self.train_cfg.early_stopping_min_delta)
            )
            if is_best:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self.save_checkpoint("best.pt", completed_epoch=True)
                logger.info("New best model saved (val_loss=%.4f).", val_loss)
            else:
                self.epochs_without_improvement += 1

            # Always save latest.pt at the end of every completed epoch for Colab recovery.
            self.save_checkpoint("latest.pt", completed_epoch=True)

            if (epoch + 1) % self.train_cfg.save_every_n_epochs == 0:
                self.save_checkpoint(
                    f"checkpoint_epoch_{epoch + 1}.pt",
                    completed_epoch=True,
                )
                self._cleanup_old_checkpoints()

            self.history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": current_lr,
                    "global_step": self.global_step,
                    "skipped_steps": self.skipped_steps,
                    "is_best": is_best,
                }
            )

            if self.epochs_without_improvement >= self.train_cfg.early_stopping_patience:
                logger.info(
                    "Early stopping triggered after %d epochs (patience=%d).",
                    epoch + 1,
                    self.train_cfg.early_stopping_patience,
                )
                break

    def _train_epoch(self) -> float:
        """Train the generator for one epoch."""
        self.generator.train()
        self._enforce_frozen_encoder()

        num_batches = len(self.train_loader)
        self._last_num_batches = num_batches
        self._last_batch_idx = None

        if num_batches == 0:
            logger.warning("Training DataLoader is empty; skipping _train_epoch().")
            self.last_train_metrics = {
                "loss_total": 0.0,
                "valid_batches": 0,
                "num_batches": 0,
                "skipped_steps": self.skipped_steps,
                "non_finite_batches": self.non_finite_batches,
            }
            return 0.0

        accum_steps = max(1, int(self.train_cfg.accumulate_grad_batches))
        use_amp = self._use_cuda_amp()

        total_loss = 0.0
        valid_batches = 0
        valid_in_group = 0
        layer_loss_sums: Dict[int, float] = {}

        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(self.train_loader):
            self._last_batch_idx = batch_idx
            if batch_idx % 10 == 0:
                logger.info(
                    "Epoch %d | Batch %d/%d",
                    self.current_epoch + 1,
                    batch_idx + 1,
                    num_batches,
                )

            encoded_text = self.tokenizer(
                batch.sentences,
                padding=True,
                truncation=True,
                max_length=self.config.data.max_sentence_length,
                return_tensors="pt",
            )
            input_ids = encoded_text["input_ids"].to(self.device)
            attention_mask = encoded_text["attention_mask"].to(self.device)
            target_tokens = batch.tokens.to(self.device)

            # Normalize by the actual size of the current accumulation window so
            # an incomplete final group is weighted consistently.
            group_start = (batch_idx // accum_steps) * accum_steps
            group_end = min(group_start + accum_steps, num_batches)
            group_size = group_end - group_start

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                gen_out = self.generator(input_ids, attention_mask, target_tokens)
                loss, metrics = self.loss_fn(gen_out.logits, target_tokens)

            unscaled_loss_val = float(loss.detach().item())
            if not math.isfinite(unscaled_loss_val):
                self.non_finite_batches += 1
                logger.warning(
                    "Non-finite loss (%s) at epoch %d batch %d/%d; skipping backward.",
                    unscaled_loss_val,
                    self.current_epoch + 1,
                    batch_idx + 1,
                    num_batches,
                )
            else:
                scaled_loss = loss / float(group_size)
                if self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                valid_in_group += 1
                valid_batches += 1
                total_loss += unscaled_loss_val
                for k, v in metrics.items():
                    if k.startswith("loss_layer_") and math.isfinite(float(v)):
                        layer_idx = int(k.rsplit("_", 1)[-1])
                        layer_loss_sums[layer_idx] = (
                            layer_loss_sums.get(layer_idx, 0.0) + float(v)
                        )

            is_step_boundary = (
                ((batch_idx + 1) % accum_steps == 0)
                or ((batch_idx + 1) == num_batches)
            )
            if is_step_boundary:
                self._step_optimizer_and_scheduler(
                    batch_idx=batch_idx,
                    num_batches=num_batches,
                    has_valid_grads=(valid_in_group > 0),
                )
                valid_in_group = 0

        avg_loss = (total_loss / valid_batches) if valid_batches > 0 else float("inf")
        epoch_metrics: Dict[str, Any] = {
            "loss_total": avg_loss,
            "valid_batches": valid_batches,
            "num_batches": num_batches,
            "skipped_steps": self.skipped_steps,
            "non_finite_batches": self.non_finite_batches,
        }
        if valid_batches > 0:
            for layer_idx, l_sum in sorted(layer_loss_sums.items()):
                epoch_metrics[f"loss_layer_{layer_idx}"] = l_sum / valid_batches
        self.last_train_metrics = epoch_metrics
        return avg_loss

    def _step_optimizer_and_scheduler(
        self,
        batch_idx: int,
        num_batches: int,
        has_valid_grads: bool,
    ) -> bool:
        """
        Clip gradients and execute synchronized optimizer + scheduler updates.

        Ensures ``scheduler.step()`` and ``global_step += 1`` run ONLY when an
        optimizer update actually occurs (skipping on non-finite gradients or
        AMP ``GradScaler`` overflow skips).
        """
        if not has_valid_grads:
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_steps += 1
            logger.warning(
                "Skipped optimizer/scheduler step at epoch %d batch %d/%d "
                "(no finite micro-batches in accumulation group).",
                self.current_epoch + 1,
                batch_idx + 1,
                num_batches,
            )
            return False

        optimizer_stepped = False
        if self.scaler is not None:
            scale_before = float(self.scaler.get_scale())
            self.scaler.unscale_(self.optimizer)
            total_norm = nn.utils.clip_grad_norm_(
                self.trainable_params,
                self.train_cfg.gradient_clip_norm,
            )
            grad_finite = math.isfinite(float(total_norm))
            self.scaler.step(self.optimizer)
            self.scaler.update()
            scale_after = float(self.scaler.get_scale())
            optimizer_stepped = (scale_after >= scale_before) and grad_finite
        else:
            total_norm = nn.utils.clip_grad_norm_(
                self.trainable_params,
                self.train_cfg.gradient_clip_norm,
            )
            grad_finite = math.isfinite(float(total_norm))
            if grad_finite:
                self.optimizer.step()
                optimizer_stepped = True

        if optimizer_stepped:
            self.scheduler.step()
            self.global_step += 1
        else:
            self.skipped_steps += 1
            logger.warning(
                "Skipped optimizer/scheduler step at epoch %d batch %d/%d "
                "(non-finite gradients or AMP GradScaler overflow).",
                self.current_epoch + 1,
                batch_idx + 1,
                num_batches,
            )

        self.optimizer.zero_grad(set_to_none=True)
        return optimizer_stepped

    @torch.no_grad()
    def validate(self) -> float:
        """Evaluate the generator on the validation set under no_grad."""
        self.generator.eval()

        num_batches = len(self.val_loader)
        if num_batches == 0:
            self.last_val_metrics = {
                "loss_total": float("inf"),
                "valid_batches": 0,
                "num_batches": 0,
            }
            return float("inf")

        use_amp = self._use_cuda_amp()
        total_loss = 0.0
        valid_batches = 0
        layer_loss_sums: Dict[int, float] = {}

        for batch in self.val_loader:
            encoded_text = self.tokenizer(
                batch.sentences,
                padding=True,
                truncation=True,
                max_length=self.config.data.max_sentence_length,
                return_tensors="pt",
            )
            input_ids = encoded_text["input_ids"].to(self.device)
            attention_mask = encoded_text["attention_mask"].to(self.device)
            target_tokens = batch.tokens.to(self.device)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                gen_out = self.generator(input_ids, attention_mask, target_tokens)
                loss, metrics = self.loss_fn(gen_out.logits, target_tokens)

            val_loss_item = float(loss.detach().item())
            if not math.isfinite(val_loss_item):
                logger.warning("Non-finite validation batch loss (%s); skipping.", val_loss_item)
                continue

            total_loss += val_loss_item
            valid_batches += 1
            for k, v in metrics.items():
                if k.startswith("loss_layer_") and math.isfinite(float(v)):
                    layer_idx = int(k.rsplit("_", 1)[-1])
                    layer_loss_sums[layer_idx] = (
                        layer_loss_sums.get(layer_idx, 0.0) + float(v)
                    )

        avg_loss = (total_loss / valid_batches) if valid_batches > 0 else float("inf")
        val_metrics: Dict[str, Any] = {
            "loss_total": avg_loss,
            "valid_batches": valid_batches,
            "num_batches": num_batches,
        }
        if valid_batches > 0:
            for layer_idx, l_sum in sorted(layer_loss_sums.items()):
                val_metrics[f"loss_layer_{layer_idx}"] = l_sum / valid_batches
        self.last_val_metrics = val_metrics
        return avg_loss

    def _expected_token_vocab_metadata(self) -> Dict[str, int]:
        """Build compatibility metadata describing vocabulary and sequence bounds."""
        return {
            "token_vocab_size": int(self.config.model.generator.token_vocab_size),
            "embedding_vocab_size": int(TOKEN_EMBEDDING_VOCAB_SIZE),
            "pad_token_id": int(self.config.model.motion_codec.pad_token_id),
            "bos_token_id": int(self.config.model.motion_codec.bos_token_id),
            "eos_token_id": int(self.config.model.motion_codec.eos_token_id),
            "num_rvq_layers": int(self.config.model.generator.num_rvq_layers),
            "max_seq_length": int(self.config.model.generator.max_seq_length),
        }

    def save_checkpoint(
        self,
        filename: str | Path,
        completed_epoch: bool = True,
        batch_idx: Optional[int] = None,
        num_batches: Optional[int] = None,
        verify: bool = True,
    ) -> Path:
        """
        Atomically save a versioned generator-only training checkpoint.

        Writes to a temporary file on the same filesystem, verifies readability
        before replacing the target path, and records completion status,
        early-stopping state, config, scaler, and RNG states.
        """
        target = Path(filename)
        path = target if target.is_absolute() else (self.checkpoint_dir / target)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")

        effective_batch_idx = (
            None if completed_epoch else (batch_idx if batch_idx is not None else self._last_batch_idx)
        )
        effective_num_batches = (
            None if completed_epoch else (num_batches if num_batches is not None else self._last_num_batches)
        )

        state: Dict[str, Any] = {
            "checkpoint_version": CHECKPOINT_FORMAT_VERSION,
            "architecture": CHECKPOINT_ARCHITECTURE,
            "token_vocab": self._expected_token_vocab_metadata(),
            "epoch": self.current_epoch,
            "completed_epoch": bool(completed_epoch),
            "batch_idx": effective_batch_idx,
            "num_batches": effective_num_batches,
            "global_step": self.global_step,
            "skipped_steps": self.skipped_steps,
            "non_finite_batches": self.non_finite_batches,
            "best_val_loss": self.best_val_loss,
            "epochs_without_improvement": self.epochs_without_improvement,
            "config": self.config.model_dump(),
            "generator": self.generator.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "rng_state": _capture_rng_state(),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }

        try:
            torch.save(state, tmp_path)
            if verify:
                self.verify_checkpoint(tmp_path)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

        logger.debug("Saved v%d checkpoint to %s (completed_epoch=%s)", CHECKPOINT_FORMAT_VERSION, path, completed_epoch)
        return path

    @staticmethod
    def verify_checkpoint(path: str | Path) -> Dict[str, Any]:
        """Load and validate structural readability of a checkpoint file."""
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        try:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise CheckpointCompatibilityError(
                f"Failed to read checkpoint '{ckpt_path}' (file may be corrupted): {exc}"
            ) from exc

        if not isinstance(state, dict):
            raise CheckpointCompatibilityError(
                f"Invalid checkpoint '{ckpt_path}': expected dict payload, got {type(state).__name__}."
            )
        return state

    def _validate_checkpoint_compatibility(self, state: Dict[str, Any], path: Path) -> None:
        """Reject legacy or mismatched checkpoints before modifying model/optimizer state."""
        version = state.get("checkpoint_version")
        if version is None:
            legacy_markers = [k for k in ("codec", "decoder") if k in state]
            raise CheckpointCompatibilityError(
                f"Incompatible legacy checkpoint '{path}': missing 'checkpoint_version' "
                f"(found legacy keys={legacy_markers or 'none'}). Legacy checkpoints "
                "used the old 512-entry vocabulary (with BOS/EOS=510/511 conflicts) and "
                "untrained codec/decoder state. Start fresh or provide a v2 generator-only checkpoint."
            )

        if version != CHECKPOINT_FORMAT_VERSION:
            raise CheckpointCompatibilityError(
                f"Unsupported checkpoint_version={version} in '{path}'; "
                f"expected version {CHECKPOINT_FORMAT_VERSION}."
            )

        arch = state.get("architecture")
        if arch != CHECKPOINT_ARCHITECTURE:
            raise CheckpointCompatibilityError(
                f"Incompatible checkpoint architecture '{arch}' in '{path}'; "
                f"expected '{CHECKPOINT_ARCHITECTURE}'."
            )

        expected_vocab = self._expected_token_vocab_metadata()
        saved_vocab = state.get("token_vocab")
        if not isinstance(saved_vocab, dict):
            raise CheckpointCompatibilityError(
                f"Checkpoint '{path}' is missing 'token_vocab' compatibility metadata."
            )
        mismatches = []
        for key, expected_val in expected_vocab.items():
            saved_val = saved_vocab.get(key)
            if saved_val != expected_val:
                mismatches.append(f"{key}: checkpoint={saved_val} vs current={expected_val}")
        if mismatches:
            raise CheckpointCompatibilityError(
                f"Incompatible vocabulary/sequence configuration in '{path}': "
                + "; ".join(mismatches)
            )

        if "generator" not in state or not isinstance(state["generator"], dict):
            raise CheckpointCompatibilityError(
                f"Checkpoint '{path}' is missing generator state_dict."
            )

        current_sd = self.generator.state_dict()
        saved_sd = state["generator"]
        missing_keys = set(current_sd.keys()) - set(saved_sd.keys())
        unexpected_keys = set(saved_sd.keys()) - set(current_sd.keys())
        if missing_keys or unexpected_keys:
            raise CheckpointCompatibilityError(
                f"Generator state_dict key mismatch in '{path}': "
                f"missing={sorted(missing_keys)[:5]}, unexpected={sorted(unexpected_keys)[:5]}"
            )
        for key, expected_tensor in current_sd.items():
            saved_tensor = saved_sd[key]
            if tuple(saved_tensor.shape) != tuple(expected_tensor.shape):
                raise CheckpointCompatibilityError(
                    f"Generator tensor shape mismatch for '{key}' in '{path}': "
                    f"checkpoint={tuple(saved_tensor.shape)} vs current={tuple(expected_tensor.shape)}"
                )

    def load_checkpoint(self, path: str | Path) -> Dict[str, Any]:
        """
        Verify compatibility and resume training state from a v2 checkpoint.

        Completed-epoch checkpoints advance to ``epoch + 1``; interrupted
        mid-epoch checkpoints resume from the start of ``epoch`` so the
        unfinished epoch is never silently skipped.
        """
        ckpt_path = Path(path)
        logger.info("Loading checkpoint from %s", ckpt_path)
        state = self.verify_checkpoint(ckpt_path)
        self._validate_checkpoint_compatibility(state, ckpt_path)

        self.generator.load_state_dict(state["generator"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])

        if self.scaler is not None and state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])

        self.global_step = int(state.get("global_step", 0))
        self.skipped_steps = int(state.get("skipped_steps", 0))
        self.non_finite_batches = int(state.get("non_finite_batches", 0))
        self.best_val_loss = float(state.get("best_val_loss", float("inf")))
        self.epochs_without_improvement = int(state.get("epochs_without_improvement", 0))

        _restore_rng_state(state.get("rng_state"))

        completed_epoch = bool(state.get("completed_epoch", False))
        saved_epoch = int(state["epoch"])
        if completed_epoch:
            self.current_epoch = saved_epoch + 1
            self.resumed_from_interrupted_epoch = False
            logger.info(
                "Resumed from completed epoch %d checkpoint (next epoch=%d, global_step=%d, best_val_loss=%.4f).",
                saved_epoch + 1,
                self.current_epoch + 1,
                self.global_step,
                self.best_val_loss,
            )
        else:
            self.current_epoch = saved_epoch
            self.resumed_from_interrupted_epoch = True
            logger.warning(
                "Checkpoint '%s' was interrupted mid-epoch (epoch %d, batch %s/%s). "
                "Resuming from the start of epoch %d so the unfinished portion is not silently skipped.",
                ckpt_path,
                saved_epoch + 1,
                state.get("batch_idx"),
                state.get("num_batches"),
                self.current_epoch + 1,
            )

        return state

    def _cleanup_old_checkpoints(self) -> None:
        """Keep only the N most recent periodic epoch checkpoints."""
        checkpoints = sorted(
            [f for f in self.checkpoint_dir.glob("checkpoint_epoch_*.pt")],
            key=os.path.getmtime,
        )
        n = self.train_cfg.keep_last_n_checkpoints
        if len(checkpoints) > n:
            for old_chk in checkpoints[:-n]:
                old_chk.unlink()
                logger.debug("Deleted old checkpoint %s", old_chk)
