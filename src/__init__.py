"""
signmotionai
============
SignMotionAI: Natural language to 3D sign language animation.

Package structure
-----------------
src/
├── constants.py        — Project-wide constants (token sizes, SMPL-X dims, etc.)
├── types.py            — Shared typed dataclasses (MotionSample, InferenceResult, …)
├── data/               — Dataset loading, tokenization, DataLoader construction
├── models/             — All neural network components
│   ├── motion_codec/   — RVQ motion codec interface (Phase 2–3)
│   ├── generator/      — Text → motion token Transformer (Phase 3)
│   └── motion_decoder/ — Token → SMPL-X motion reconstruction (Phase 5)
├── training/           — Training loops, loss functions, LR schedulers
├── inference/          — End-to-end inference pipeline
├── api/                — FastAPI application (Phase 6)
├── evaluation/         — Quantitative metrics (FID, diversity, BPE-FID)
└── utils/              — Logging, config loading, checkpointing utilities
"""

__version__ = "0.1.0"
__author__ = "SignMotionAI Team"
