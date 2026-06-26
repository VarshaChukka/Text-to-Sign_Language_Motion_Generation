"""
signmotionai.training
=====================
Training infrastructure for SignMotionAI (Phase 4).

Planned modules
---------------
trainer.py       — Main Trainer class: orchestrates the training loop
losses.py        — Loss functions (cross-entropy, label smoothing, auxiliary losses)
schedulers.py    — Learning rate schedulers (warmup + cosine decay)
callbacks.py     — Training callbacks (checkpointing, early stopping, TensorBoard)
checkpointing.py — Model checkpoint save/load utilities
metrics.py       — Training metrics accumulation and reporting
"""
