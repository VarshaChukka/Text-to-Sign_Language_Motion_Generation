"""
signmotionai.training.losses
============================
Loss functions for training the SignMotionAI Generator.

Specifically, implements the Cross-Entropy loss over the discrete
RVQ token space, supporting multiple hierarchical layers and padding masks.
"""

from __future__ import annotations

from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

class RVQCrossEntropyLoss(nn.Module):
    """
    Computes Cross Entropy Loss across all RVQ layers.

    The Generator outputs a list of logits, one for each RVQ layer.
    The targets are a single tensor of shape ``(B, L, T)``.

    Parameters
    ----------
    ignore_index : int
        The pad token ID to ignore during loss computation.
        Defaults to 512 (``PAD_TOKEN_ID``), which is outside the RVQ
        codebook [0, 511].  Using 0 here would silently drop all genuine
        token-0 targets from supervision — see ``src/constants.py`` for
        the full rationale.
    label_smoothing : float, default=0.0
        Amount of label smoothing to apply.
    reduction : str, default='mean'
        Reduction to apply across the batch and sequence lengths ('mean' or 'sum').
    layer_weights : List[float], optional
        Optional list of weights to scale each layer's loss. If None,
        all layers are weighted equally (1.0).
    """

    def __init__(
        self,
        ignore_index: int = 512,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        layer_weights: List[float] = None,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.layer_weights = layer_weights

        # Always reduce internally with "sum": using CrossEntropyLoss's own
        # "mean" reduction divides by the non-ignored element count, which
        # is 0/0 = nan when a layer is entirely padding. We do the division
        # ourselves below, clamped to avoid nan, then honor self.reduction.
        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            reduction="sum",
        )

    def forward(
        self, logits: List[torch.Tensor], targets: torch.Tensor
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the layer-wise and aggregated total loss.

        Parameters
        ----------
        logits : List[torch.Tensor]
            List of ``L`` tensors, each of shape ``(B, T, V)``.
        targets : torch.Tensor
            Target tokens of shape ``(B, L, T)``.

        Returns
        -------
        total_loss : torch.Tensor
            The aggregated scalar loss.
        metrics : Dict[str, float]
            Dictionary containing the total loss and individual layer losses.
        """
        num_layers = len(logits)
        if targets.shape[1] != num_layers:
            raise ValueError(
                f"Number of logit layers ({num_layers}) does not match "
                f"target layers ({targets.shape[1]})."
            )

        if self.layer_weights is not None and len(self.layer_weights) != num_layers:
            raise ValueError(
                f"Length of layer_weights ({len(self.layer_weights)}) must match "
                f"number of layers ({num_layers})."
            )

        total_loss = 0.0
        metrics = {}

        for i in range(num_layers):
            # Logits: (B, T, V) -> (B*T, V) for CrossEntropyLoss
            # Alternatively, CrossEntropyLoss accepts (B, V, T), so we can transpose
            layer_logits = logits[i].transpose(1, 2)  # (B, V, T)
            layer_targets = targets[:, i, :]          # (B, T)

            # Sum-reduced cross entropy for layer i.
            layer_loss_sum = self.loss_fn(layer_logits, layer_targets)

            if self.reduction == "mean":
                num_valid = (layer_targets != self.ignore_index).sum().clamp(min=1)
                layer_loss = layer_loss_sum / num_valid
            else:  # "sum"
                layer_loss = layer_loss_sum

            weight = self.layer_weights[i] if self.layer_weights else 1.0
            total_loss = total_loss + (layer_loss * weight)

            # Record metric for logging
            metrics[f"loss_layer_{i}"] = layer_loss.item()

        metrics["loss_total"] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        return total_loss, metrics
