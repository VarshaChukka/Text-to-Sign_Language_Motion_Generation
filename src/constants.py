"""
signmotionai.constants
======================
Project-wide constants for SignMotionAI.

All "magic numbers" and fixed values are centralized here to ensure
consistency across the entire codebase. Always import from this module
rather than hardcoding values in individual modules.

Design note
-----------
Constants are grouped by domain and annotated with their origin so that
future engineers understand *why* each value exists, not just what it is.
"""

# ---------------------------------------------------------------------------
# Motion Token Constants
# (Source: Motion-S dataset, Residual Vector Quantization codebook)
# ---------------------------------------------------------------------------

TOKEN_VOCAB_SIZE: int = 512
"""
Number of discrete tokens in the RVQ motion codebook (per layer).
Each of the 6 RVQ layers uses this same codebook size.
Token values are integers in the range [0, TOKEN_VOCAB_SIZE - 1].
"""

NUM_RVQ_LAYERS: int = 6
"""
Number of Residual Vector Quantization (RVQ) layers in the Motion-S codec.

Layer breakdown:
  Layer 0 — base_tokens    : Coarsest motion representation
  Layer 1 — residual_1     : First-level refinement
  Layer 2 — residual_2     : Second-level refinement
  Layer 3 — residual_3     : Third-level refinement
  Layer 4 — residual_4     : Fourth-level refinement
  Layer 5 — residual_5     : Finest motion refinement

Each subsequent layer encodes the quantization residual from the
previous layer, enabling progressive and hierarchical reconstruction.
"""

RVQ_LAYER_NAMES: tuple[str, ...] = (
    "base_tokens",
    "residual_1",
    "residual_2",
    "residual_3",
    "residual_4",
    "residual_5",
)
"""
Ordered names of the RVQ token columns as they appear in the dataset CSV.
Index 0 is coarsest (base); index 5 is finest (residual_5).
"""

# ---------------------------------------------------------------------------
# Special token IDs (all outside the genuine motion-token codebook [0, 511])
# ---------------------------------------------------------------------------
#
# Token-ID layout
# ---------------
#   [0 … 511]  — genuine RVQ motion codes (the full codebook)
#      512      — PAD  : batch-padding sentinel; no motion meaning
#      513      — BOS  : beginning-of-sequence; prepended by _shift_right
#      514      — EOS  : end-of-sequence; reserved for future autoregressive stop
#
# BOS and EOS were previously 510 and 511, which are valid motion-code IDs.
# That conflict caused two problems:
#   1. The generator's teacher-forcing input could corrupt embeddings of
#      genuine codes 510/511 by routing BOS/EOS through the same rows.
#   2. Any loss masking or codebook lookup using those IDs would alias
#      genuine motion tokens, silently degrading training signal.
#
# Moving them to 513 / 514 (beyond the codebook) eliminates both problems.
# The decoder-input embedding table must have >= 515 rows (0–514 inclusive)
# while the output projection stays at exactly 512 classes (genuine codes only).

PAD_TOKEN_ID: int = 512
"""
Padding token ID used to align variable-length sequences in batches.

The RVQ codebook occupies IDs [0, 511].  Token ID 0 is a **genuine**
motion code that appears in real training samples; using 0 as the pad
token would cause:

  1. ``nn.Embedding(padding_idx=0)`` zeroing and blocking gradients for
     the token-0 embedding row.
  2. ``nn.CrossEntropyLoss(ignore_index=0)`` silently discarding all
     positions whose ground-truth target equals 0.

PAD=512 avoids both problems.  Any code that previously used ``0`` for
padding **must** use this constant instead.
"""

BOS_TOKEN_ID: int = 513
"""
Beginning-of-sequence token ID.

Prepended by ``SignMotionGenerator._shift_right`` to form the teacher-
forced decoder input.  Value 513 is outside the genuine motion-code
range [0, 511] and outside the pad sentinel (512), so it has no
unintended alias in either the codebook or the loss function.

Previously 510 (a valid motion code) — changed to 513.
"""

EOS_TOKEN_ID: int = 514
"""
End-of-sequence token ID.

Reserved for future autoregressive stopping logic; not yet consumed
by the loss or the generator.  Value 514 is beyond the codebook,
PAD (512), and BOS (513).

Previously 511 (a valid motion code) — changed to 514.
"""

MOTION_TOKEN_ID_RANGE: tuple[int, int] = (0, 511)
"""
Inclusive range of genuine RVQ motion token IDs.

All 512 values in [0, 511] are real motion codes that may appear in
training data.  None of them is reserved for padding, BOS, or EOS —
those sentinels now live at 512, 513, and 514 respectively.
"""

TOKEN_EMBEDDING_VOCAB_SIZE: int = TOKEN_VOCAB_SIZE + 3
"""
Total number of rows in the **decoder-input** token embedding table.

Breakdown:
  TOKEN_VOCAB_SIZE (512)  — genuine motion-code rows [0, 511]
  + 1 row at index 512    — PAD_TOKEN_ID  (zero vector, no gradient)
  + 1 row at index 513    — BOS_TOKEN_ID  (learned)
  + 1 row at index 514    — EOS_TOKEN_ID  (learned; reserved)
  ─────────────────────────────────────────────────────
  = 515 rows total

The **output** projection is *not* affected — it remains at exactly
TOKEN_VOCAB_SIZE (512) classes because the generator predicts only
genuine motion codes, never PAD / BOS / EOS.
"""


# ---------------------------------------------------------------------------
# SMPL-X Body Model Constants
# (Source: SMPL-X paper, Meshcapade MoCapade pipeline)
# ---------------------------------------------------------------------------

SMPLX_NUM_BODY_JOINTS: int = 22
"""Number of body joints in the SMPL-X model (torso, limbs; excludes hands/face)."""

SMPLX_NUM_HAND_JOINTS: int = 15
"""Number of joints per individual hand in the SMPL-X model."""

SMPLX_NUM_HANDS: int = 2
"""Number of hands modeled (left + right)."""

SMPLX_TOTAL_HAND_JOINTS: int = SMPLX_NUM_HAND_JOINTS * SMPLX_NUM_HANDS
"""Total hand joints across both hands: 15 × 2 = 30."""

SMPLX_NUM_FACE_EXPRESSION_PARAMS: int = 10
"""
Number of facial expression blend-shape coefficients (psi parameters).
Controls nuanced facial expressions critical for sign language.
"""

SMPLX_NUM_SHAPE_PARAMS: int = 10
"""
Number of body shape parameters (beta coefficients).
Encodes the signer's unique body morphology.
"""

SMPLX_MOTION_DIM: int = 668
"""
Total dimensionality of the SMPL-X motion feature vector per frame.

Approximate breakdown:
  Global orientation: 3 (axis-angle)
  Body pose:          22 × 6 = 132 (6D rotation representation)
  Left hand pose:     15 × 6 = 90
  Right hand pose:    15 × 6 = 90
  Facial expression:  10
  Body shape (beta):  10
  Translation:        3
  [Additional dims to reach 668 depend on encoder specifics]
"""

# ---------------------------------------------------------------------------
# Dataset Column Names
# (Source: Motion-S Kaggle dataset schema)
# ---------------------------------------------------------------------------

DATASET_SENTENCE_COL: str = "sentence"
"""CSV column name for the natural language input sentence."""

DATASET_GLOSS_COL: str = "gloss"
"""CSV column name for the sign language gloss sequence."""

DATASET_BASE_TOKEN_COL: str = "base_tokens"
"""CSV column name for the coarsest RVQ token layer."""

DATASET_RESIDUAL_COLS: tuple[str, ...] = (
    "residual_1",
    "residual_2",
    "residual_3",
    "residual_4",
    "residual_5",
)
"""Ordered column names for the 5 RVQ residual token layers."""

DATASET_ALL_TOKEN_COLS: tuple[str, ...] = (
    DATASET_BASE_TOKEN_COL,
) + DATASET_RESIDUAL_COLS
"""All 6 token columns in hierarchical order (base → finest residual)."""

DATASET_REQUIRED_COLS: tuple[str, ...] = (
    DATASET_SENTENCE_COL,
    DATASET_GLOSS_COL,
) + DATASET_ALL_TOKEN_COLS
"""
All columns that must be present in the dataset CSV for the pipeline to function.
Used for upfront schema validation during data loading.
"""

DATASET_ID_COL_CANDIDATES: tuple[str, ...] = ("id", "file_id")
"""
Candidate column names for the raw dataset's per-row unique identifier.

Used to resolve auxiliary raw files that are NOT stored inline in the CSV:
  - ``Train_bvh/{id}.bvh``
  - ``Motion-Features/{id}.npy``

The first column name found (in this order) in the CSV header is used as
the identifier column for a given file. If neither is present, samples are
still processed but auxiliary file resolution is skipped (bvh/motion-feature
paths are recorded as unavailable).
"""

MOTION_FEATURES_EXTENSION: str = ".npy"
"""File extension for raw SMPL-X motion feature arrays."""

BVH_EXTENSION: str = ".bvh"
"""File extension for raw BioVision Hierarchy motion capture files."""

# ---------------------------------------------------------------------------
# File / Artifact Extensions
# ---------------------------------------------------------------------------

CHECKPOINT_EXTENSION: str = ".pt"
"""File extension for PyTorch model checkpoint files."""

CONFIG_EXTENSION: str = ".yaml"
"""File extension for YAML configuration files."""

LOG_EXTENSION: str = ".log"
"""File extension for plain-text log files."""

# ---------------------------------------------------------------------------
# Numerical Constants
# ---------------------------------------------------------------------------

EPSILON: float = 1e-8
"""Small constant for numerical stability (e.g., in loss denominators)."""

LARGE_NUMBER: float = 1e9
"""Large constant used for additive masking in attention mechanisms."""

NEG_INFINITY: float = float("-inf")
"""Negative infinity — used to mask invalid positions in softmax computations."""