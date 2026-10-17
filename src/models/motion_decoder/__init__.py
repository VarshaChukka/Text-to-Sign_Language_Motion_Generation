"""
signmotionai.models.motion_decoder
===================================
Motion reconstruction module (Phase 4.2).

Responsible for projecting continuous RVQ embeddings into 668-dimensional
SMPL-X motion features via the ``MLPMotionDecoder``.
"""

from src.models.motion_decoder.mlp_decoder import MLPMotionDecoder

__all__ = ["MLPMotionDecoder"]
