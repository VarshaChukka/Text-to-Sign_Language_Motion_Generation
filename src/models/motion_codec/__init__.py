"""
signmotionai.models.motion_codec
=================================
Motion Codec module (Phase 4.2).

Responsible for mapping discrete hierarchical RVQ motion tokens back to
a continuous latent embedding space via the ``MotionCodec``.
"""

from src.models.motion_codec.codebook import MotionCodec

__all__ = ["MotionCodec"]
