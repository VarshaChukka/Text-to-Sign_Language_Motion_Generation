"""
signmotionai.models.motion_codec
================================
Interface to the Residual Vector Quantization (RVQ) motion codec.

Background
----------
The Motion-S dataset was generated using a pre-trained RVQ-VAE that encodes
continuous SMPL-X motion feature vectors (668-dim) into 6 discrete token
layers (base + 5 residuals), each with vocabulary size 512.

Phase scope
-----------
Phase 2–3 (current):
    This module provides token embedding lookup tables and utilities for
    working with the pre-existing token representation. We do NOT retrain
    the codec.

Phase 5:
    Implement the RVQ decoder to reconstruct continuous motion features
    from the generated token sequences.

Planned modules
---------------
embeddings.py  — Learnable token embedding tables for all 6 RVQ layers
decoder.py     — RVQ decoder: tokens → SMPL-X features (Phase 5)
codebook.py    — Codebook management utilities (Phase 5)
"""
