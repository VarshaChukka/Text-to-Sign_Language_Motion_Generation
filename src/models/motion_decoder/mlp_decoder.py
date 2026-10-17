"""
signmotionai.models.motion_decoder.mlp_decoder
================================================
MLP-based Motion Decoder for continuous features.

This module is responsible for projecting the summed continuous embeddings
(output by the MotionCodec) into the final 668-dimensional SMPL-X motion
feature space.

Architecture
------------
The decoder is a configurable Multi-Layer Perceptron (MLP) constructed dynamically
from the ``MotionDecoderConfig``.

::

    Input: (B, T, 512) from MotionCodec

    Linear(512, hidden_dims[0])
    [LayerNorm] (if configured)
    Activation (GELU, ReLU, etc.)
    Dropout
    ... (repeats for all hidden_dims) ...
    Linear(hidden_dims[-1], 668)
    [Output Activation] (if configured)
    [Normalization / Clamping] (if configured)

    Output: (B, T, 668) SMPL-X features

Usage
-----
::

    from src.utils.config import ConfigLoader
    from src.models.motion_decoder.mlp_decoder import MLPMotionDecoder

    config = ConfigLoader.load()
    decoder = MLPMotionDecoder(config.model.motion_decoder)

    # features: (batch, seq_len, code_dim)
    smplx_features = decoder(features)
    # smplx_features: (batch, seq_len, 668)
"""

from __future__ import annotations

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.config import MotionDecoderConfig
from src.utils.logging import get_logger

logger: logging.Logger = get_logger(__name__)


class MLPMotionDecoder(nn.Module):
    """
    MLP Motion Decoder.

    Projects latent embeddings to full SMPL-X parameter vectors.

    Parameters
    ----------
    config : MotionDecoderConfig
        Decoder configuration specifying architecture, MLP hidden dims,
        dropout, activation, and post-processing flags.
    """

    def __init__(self, config: MotionDecoderConfig) -> None:
        super().__init__()
        self.config = config
        mlp_config = config.mlp

        self.input_dim = config.input_dim
        self.output_dim = config.output_dim

        # Build the MLP layers dynamically
        layers: list[nn.Module] = []
        current_dim = self.input_dim

        for hidden_dim in mlp_config.hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))

            if mlp_config.use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))

            layers.append(self._get_activation(mlp_config.activation))

            if mlp_config.dropout > 0.0:
                layers.append(nn.Dropout(p=mlp_config.dropout))

            current_dim = hidden_dim

        # Final projection to SMPL-X space
        layers.append(nn.Linear(current_dim, self.output_dim))

        # Optional output activation
        if config.output_activation:
            layers.append(self._get_activation(config.output_activation))

        self.network = nn.Sequential(*layers)

        self._init_weights()

        logger.info(
            "MLPMotionDecoder initialised: %d → %s → %d  params=%s",
            self.input_dim,
            mlp_config.hidden_dims,
            self.output_dim,
            f"{self.num_parameters():,}",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode latent embeddings into SMPL-X features.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(batch, seq_len, input_dim)``. Latent embeddings.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, seq_len, output_dim)``. SMPL-X features.
        """
        # Pass through the MLP
        out = self.network(x)

        # Apply optional post-processing
        if self.config.normalize_output:
            # L2 normalization along the feature dimension
            out = F.normalize(out, p=2.0, dim=-1)

        if self.config.clamp_output:
            # Clamp outputs to valid ranges (approximate for SMPL-X axis-angle)
            # Typically bounds are loose enough to prevent extreme gradient explosions
            out = torch.clamp(out, min=-10.0, max=10.0)

        return out

    def _get_activation(self, name: str) -> nn.Module:
        """Factory for activation functions."""
        name = name.lower()
        if name == "gelu":
            return nn.GELU()
        if name == "relu":
            return nn.ReLU()
        if name == "silu":
            return nn.SiLU()
        if name == "tanh":
            return nn.Tanh()
        if name == "sigmoid":
            return nn.Sigmoid()

        logger.warning("Unknown activation '%s', defaulting to GELU.", name)
        return nn.GELU()

    def _init_weights(self) -> None:
        """Xavier uniform initialization for linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
