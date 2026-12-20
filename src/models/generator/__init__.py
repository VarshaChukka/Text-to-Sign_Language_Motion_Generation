"""
signmotionai.models.generator
==============================
Text-to-motion-token Transformer (Phase 4.1).

Architecture overview
---------------------
The generator is a seq2seq Transformer that maps a natural language
sentence (encoded by a pre-trained text encoder) to a sequence of
multi-layer RVQ motion tokens.

Key design decisions
--------------------
1. **Pre-trained text encoder** (Flan-T5 base by default):
   The encoder is frozen in early training phases to reduce the number of
   learnable parameters and stabilise training.

2. **Hierarchical token generation**:
   The 6 RVQ token layers are generated via the sequential strategy:
   one autoregressive decoder pass per layer, sharing the same encoder memory.

3. **Teacher forcing** during training:
   Ground-truth token sequences from the dataset are used as decoder inputs,
   with a cross-entropy loss over the vocabulary of size 512.

Public API
----------
- ``SignMotionGenerator``     — full seq2seq model
- ``GeneratorOutput``         — typed output dataclass
- ``TextEncoder``             — Flan-T5 encoder wrapper
- ``MotionTokenDecoder``      — autoregressive Transformer decoder
- ``MotionTokenEmbedding``    — RVQ token embedding layer
- ``SinusoidalPositionalEncoding`` — fixed sinusoidal PE
- ``LearnedPositionalEncoding``    — learnable PE
- ``build_positional_encoding``    — PE factory
"""

from src.models.generator.encoder import TextEncoder
from src.models.generator.embeddings import (
    MotionTokenEmbedding,
    SinusoidalPositionalEncoding,
    LearnedPositionalEncoding,
    build_positional_encoding,
)
from src.models.generator.decoder import MotionTokenDecoder
from src.models.generator.model import SignMotionGenerator, GeneratorOutput

__all__ = [
    "SignMotionGenerator",
    "GeneratorOutput",
    "TextEncoder",
    "MotionTokenDecoder",
    "MotionTokenEmbedding",
    "SinusoidalPositionalEncoding",
    "LearnedPositionalEncoding",
    "build_positional_encoding",
]
