"""
signmotionai.training.trainer
=============================
Main training loop and optimization logic.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Optional, Dict

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.utils.config import SignMotionConfig
from src.utils.logging import get_logger
from src.models.generator.model import SignMotionGenerator
from src.models.motion_codec.codebook import MotionCodec
from src.models.motion_decoder.mlp_decoder import MLPMotionDecoder
from src.training.losses import RVQCrossEntropyLoss
from src.training.schedulers import build_scheduler


logger: logging.Logger = get_logger(__name__)


class Trainer:
    """
    Handles the training loop for the SignMotionAI architecture.

    Integrates the Generator, MotionCodec, and MotionDecoder.
    Currently supervises the Generator via RVQ CrossEntropyLoss.
    Executes the full forward pass to validate architecture integration.
    """

    def __init__(
        self,
        config: SignMotionConfig,
        generator: SignMotionGenerator,
        codec: MotionCodec,
        decoder: MLPMotionDecoder,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        tokenizer: Optional[Any] = None,
    ):
        self.config = config
        self.train_cfg = config.training
        self.device = device

        self.generator = generator.to(self.device)
        self.codec = codec.to(self.device)
        self.decoder = decoder.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        # Tokenization of MotionBatch.sentences happens here, not in the
        # data pipeline's collate_fn — Phase 3's MotionBatch intentionally
        # carries raw sentences only. A tokenizer can be injected (e.g. for
        # testing with a lightweight mock); otherwise the real text encoder's
        # tokenizer is loaded lazily.
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model.text_encoder.name
            )

        self.loss_fn = RVQCrossEntropyLoss(
            ignore_index=config.model.motion_codec.pad_token_id,
            label_smoothing=self.train_cfg.label_smoothing
        ).to(self.device)

        # Collect trainable parameters (generator, codec, decoder)
        trainable_params = [
            p for m in [self.generator, self.codec, self.decoder]
            for p in m.parameters() if p.requires_grad
        ]

        self.optimizer = AdamW(
            trainable_params,
            lr=self.train_cfg.learning_rate,
            weight_decay=self.train_cfg.weight_decay,
        )

        total_steps = self.train_cfg.num_epochs * len(self.train_loader) // self.train_cfg.accumulate_grad_batches
        self.scheduler = build_scheduler(
            optimizer=self.optimizer,
            config=self.train_cfg,
            total_steps=total_steps
        )

        self.scaler = torch.amp.GradScaler('cuda') if self.device.type == "cuda" else None

        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0

        # Setup output dirs
        self.checkpoint_dir = Path(config.paths.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train(self) -> None:
        """Main training loop across epochs."""
        logger.info("Starting training on %s", self.device)
        logger.info("Total epochs: %d", self.train_cfg.num_epochs)

        for epoch in range(self.current_epoch, self.train_cfg.num_epochs):
            self.current_epoch = epoch

            # Train one epoch
            train_loss = self._train_epoch()

            # Validate
            val_loss = self.validate()

            logger.info(
                f"Epoch {epoch + 1}/{self.train_cfg.num_epochs} "
                f"- Train Loss: {train_loss:.4f} "
                f"- Val Loss: {val_loss:.4f} "
                f"- LR: {self.scheduler.get_last_lr()[0]:.6f}"
            )

            # Checkpointing & Early Stopping
            is_best = val_loss < (self.best_val_loss - self.train_cfg.early_stopping_min_delta)
            if is_best:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self.save_checkpoint("best.pt")
                logger.info("New best model saved.")
            else:
                self.epochs_without_improvement += 1

            if (epoch + 1) % self.train_cfg.save_every_n_epochs == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}.pt")
                self._cleanup_old_checkpoints()

            if self.epochs_without_improvement >= self.train_cfg.early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch + 1} epochs.")
                break

    def _train_epoch(self) -> float:
        logger.info("Entered _train_epoch()")
        """Train for one epoch."""
        self.generator.train()
        self.codec.train()
        self.decoder.train()

        total_loss = 0.0
        num_batches = len(self.train_loader)
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(self.train_loader):
            if batch_idx % 10 == 0:
                logger.info(
                    f"Epoch {self.current_epoch + 1} | Batch {batch_idx + 1}/{num_batches}"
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

            # Mixed precision context
            with torch.autocast(device_type=self.device.type, enabled=self.scaler is not None):
                # 1. Generator forward
                gen_out = self.generator(input_ids, attention_mask, target_tokens)

                # 2. RVQ Loss
                loss, metrics = self.loss_fn(gen_out.logits, target_tokens)

                # Scale loss for gradient accumulation
                loss = loss / self.train_cfg.accumulate_grad_batches

                # 3. Codec & Decoder forward (Teacher Forced integration check)
                # We execute this to satisfy the architecture requirement
                # even if gradients from continuous space aren't explicitly supervised yet.
                codec_out = self.codec(target_tokens)
                decoder_out = self.decoder(codec_out)

            # Backward pass
            if self.scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Optimizer step
            if (batch_idx + 1) % self.train_cfg.accumulate_grad_batches == 0 or (batch_idx + 1) == num_batches:
                if self.scaler:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        [p for m in [self.generator, self.codec, self.decoder] for p in m.parameters()],
                        self.train_cfg.gradient_clip_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    nn.utils.clip_grad_norm_(
                        [p for m in [self.generator, self.codec, self.decoder] for p in m.parameters()],
                        self.train_cfg.gradient_clip_norm
                    )
                    self.optimizer.step()

                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

            total_loss += loss.item() * self.train_cfg.accumulate_grad_batches
        logger.info("Leaving _train_epoch()")
        return total_loss / num_batches

    @torch.no_grad()
    def validate(self) -> float:
        """Evaluate the model on the validation set."""
        self.generator.eval()
        self.codec.eval()
        self.decoder.eval()

        total_loss = 0.0
        num_batches = len(self.val_loader)

        if num_batches == 0:
            return float('inf')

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

            with torch.autocast(device_type=self.device.type, enabled=self.scaler is not None):
                gen_out = self.generator(input_ids, attention_mask, target_tokens)
                loss, _ = self.loss_fn(gen_out.logits, target_tokens)

                # Execute full pipeline
                codec_out = self.codec(target_tokens)
                decoder_out = self.decoder(codec_out)

            total_loss += loss.item()

        return total_loss / num_batches

    def save_checkpoint(self, filename: str) -> None:
        """Save training state."""
        path = self.checkpoint_dir / filename
        state = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "generator": self.generator.state_dict(),
            "codec": self.codec.state_dict(),
            "decoder": self.decoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
        }
        if self.scaler:
            state["scaler"] = self.scaler.state_dict()

        torch.save(state, path)
        logger.debug(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str | Path) -> None:
        """Resume from a saved checkpoint."""
        logger.info(f"Loading checkpoint from {path}")
        state = torch.load(path, map_location=self.device)

        self.current_epoch = state["epoch"] + 1
        self.global_step = state["global_step"]
        self.best_val_loss = state.get("best_val_loss", float('inf'))

        self.generator.load_state_dict(state["generator"])
        self.codec.load_state_dict(state["codec"])
        self.decoder.load_state_dict(state["decoder"])

        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])

        if self.scaler and "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])

    def _cleanup_old_checkpoints(self) -> None:
        """Keep only the N most recent epoch checkpoints."""
        checkpoints = sorted(
            [f for f in self.checkpoint_dir.glob("checkpoint_epoch_*.pt")],
            key=os.path.getmtime
        )
        # Keep last N
        n = self.train_cfg.keep_last_n_checkpoints
        if len(checkpoints) > n:
            for old_chk in checkpoints[:-n]:
                old_chk.unlink()
                logger.debug(f"Deleted old checkpoint {old_chk}")
