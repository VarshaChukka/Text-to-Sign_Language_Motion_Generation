"""
signmotionai.evaluation
========================
Quantitative evaluation metrics for SignMotionAI (Phase 4+).

Planned metrics
---------------
- **Token Accuracy**: Exact-match accuracy per RVQ layer token.
- **Sequence Accuracy**: Full sequence exact-match rate.
- **FID (Fréchet Inception Distance)**: Distribution distance between
  generated and ground-truth motion feature distributions.
- **Diversity**: Average pairwise distance between generated motion samples.
- **Multimodality**: Variance of generated motions for the same text input.

Planned modules
---------------
token_metrics.py   — Per-token and per-sequence accuracy metrics
motion_metrics.py  — FID, diversity, multimodality over SMPL-X features
evaluator.py       — Evaluator class: runs all metrics on a validation set
"""
