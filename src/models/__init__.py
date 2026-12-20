"""
signmotionai.models
===================
Neural network components for SignMotionAI.

Sub-packages
------------
motion_codec/
    Interface to the pre-trained RVQ motion codec from the Motion-S dataset.
    Provides token embedding lookup and (Phase 5) sequence-to-motion decoding.

generator/
    Text-to-motion-token Transformer.
    Encodes natural language input and autoregressively generates 6-layer
    RVQ token sequences.

motion_decoder/
    Motion reconstruction module.
    Converts generated RVQ token sequences back to continuous SMPL-X
    motion feature vectors for 3D animation rendering.
"""
