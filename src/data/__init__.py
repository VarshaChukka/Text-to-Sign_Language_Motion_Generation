"""
signmotionai.data
=================
Data pipeline for SignMotionAI.

Responsibilities (implemented progressively across phases)
----------------------------------------------------------
Phase 2:
  - Load and validate the Motion-S CSV dataset.
  - Parse RVQ token sequences from string representations.
  - Compute dataset statistics (EDA).
  - Split into train / validation / test sets with reproducible seeding.
  - Implement PyTorch Dataset and DataLoader wrappers.
  - Tokenize natural language sentences using the text encoder's tokenizer.

Modules (to be added in Phase 2)
---------------------------------
dataset.py     — MotionSDataset (torch.utils.data.Dataset)
dataloader.py  — DataLoader factory with collation and padding
preprocessor.py — Token parsing, text normalization, split generation
statistics.py  — DatasetStats computation and reporting
"""
