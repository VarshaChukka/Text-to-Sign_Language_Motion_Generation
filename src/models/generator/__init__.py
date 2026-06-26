"""
signmotionai.models.generator
==============================
Text-to-motion-token Transformer (Phase 3).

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
   The 6 RVQ token layers can be generated via two strategies:
   - Sequential: generate all 6 layers autoregressively (simpler, slower).
   - Parallel: generate all layers simultaneously with shared decoder
     (faster, more complex, added in a later iteration).
   Phase 3 starts with the sequential strategy.

3. **Teacher forcing** during training:
   Ground-truth token sequences from the dataset are used as decoder inputs,
   with a cross-entropy loss over the vocabulary of size 512.

Planned modules (Phase 3)
--------------------------
model.py          — SignMotionGenerator: full seq2seq model
encoder.py        — TextEncoder wrapper around HuggingFace model
decoder.py        — MotionTokenDecoder: autoregressive Transformer decoder
embeddings.py     — Token + positional embedding layers
attention.py      — Custom attention variants if needed
"""
