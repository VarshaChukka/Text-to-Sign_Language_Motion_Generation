"""
signmotionai.inference
=======================
End-to-end inference pipeline for SignMotionAI (Phase 5).

Responsibility
--------------
Orchestrate the full text → animation pipeline:
  1. Tokenize the input sentence with the text encoder tokenizer.
  2. Encode with the pre-trained text encoder.
  3. Generate RVQ motion tokens autoregressively with the trained generator.
  4. Reconstruct continuous SMPL-X features from tokens (motion decoder).
  5. Serialize and return the result for the API or direct use.

Planned modules (Phase 5–6)
----------------------------
pipeline.py      — InferencePipeline: orchestrates the full end-to-end pipeline
sampler.py       — Token sampling strategies (greedy, top-k, top-p, beam search)
postprocessor.py — SMPL-X feature post-processing and smoothing
serializer.py    — Convert InferenceResult to JSON / binary for the API
"""
