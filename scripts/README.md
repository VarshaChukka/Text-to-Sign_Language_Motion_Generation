# scripts/README.md

# SignMotionAI — Scripts

This directory contains standalone executable scripts for training, evaluation, data processing, and utilities.
Scripts are designed to be run from the **project root** directory.

---

## Planned Scripts (added each phase)

| Script | Phase | Description |
|---|---|---|
| `download_data.py` | 2 | Download and organize the Kaggle dataset |
| `preprocess.py` | 2 | Convert raw CSV tokens to processed PyTorch tensors |
| `compute_stats.py` | 2 | Compute and print dataset statistics |
| `train.py` | 4 | Main training entry point (Colab + Docker compatible) |
| `evaluate.py` | 4 | Evaluate a trained checkpoint on the test set |
| `export_model.py` | 5 | Export model for production inference |
| `run_inference.py` | 5 | CLI tool to generate animation for a sentence |

---

## Usage Pattern

All scripts follow a consistent pattern:

```bash
# From the project root
python scripts/train.py --config configs/base.yaml --device cuda
```

Scripts load config via `ConfigLoader`, so all paths are controllable
through environment variables (`.env` or shell exports).

---

## Google Colab Usage

In Colab, mount Google Drive and set environment variables before running:

```python
from google.colab import drive
drive.mount('/content/drive')

import os
os.environ['DATA_RAW_DIR'] = '/content/drive/MyDrive/signmotionai/data/raw'
os.environ['CHECKPOINT_DIR'] = '/content/drive/MyDrive/signmotionai/checkpoints'

# Then run the training script
%run scripts/train.py
```
