# SignMotionAI

> **End-to-end AI application converting natural language into realistic 3D sign language animations.**

SignMotionAI learns a mapping from natural language text → hierarchical motion tokens → continuous SMPL-X motion features → 3D avatar animation, using the [Motion-S dataset](https://www.kaggle.com/) as its foundation.

---

## System Architecture

```
Natural Language Text
        │
        ▼
┌─────────────────────┐
│   Text Encoder      │  Pre-trained Flan-T5 (frozen)
│   (HuggingFace)     │
└─────────┬───────────┘
          │  Contextual embeddings
          ▼
┌─────────────────────┐
│  Motion Token       │  Custom Transformer decoder
│  Generator          │  Autoregressive, 6-layer RVQ output
└─────────┬───────────┘
          │  Discrete RVQ tokens (6 × T)
          ▼
┌─────────────────────┐
│  Motion Decoder     │  Learned MLP / Transformer
│  (RVQ → SMPL-X)    │  Tokens → 668-dim motion features
└─────────┬───────────┘
          │  Continuous SMPL-X pose sequences
          ▼
┌─────────────────────┐
│  3D Avatar          │  React + Three.js + React Three Fiber
│  Renderer           │  Browser-based real-time rendering
└─────────────────────┘
```

---

## Dataset

**Motion-S: Text-to-Sign Motion Generation**

| Property | Value |
|---|---|
| Samples | ~12,468 |
| Body Model | SMPL-X (22 body + 30 hand + 10 face params) |
| Motion Dim | 668 per frame |
| Token Layers | 6 (base + 5 residuals via RVQ) |
| Vocab Size | 512 tokens per layer |
| Gloss Vocab | 4,212 unique glosses |

---

## Project Roadmap

| Phase | Description | Status |
|---|---|---|
| **1** | Project Foundation | ✅ Complete |
| **2** | Dataset & Data Pipeline | 🔲 Pending |
| **3** | Transformer Architecture | 🔲 Pending |
| **4** | Model Training & Evaluation (Colab) | 🔲 Pending |
| **5** | Motion Reconstruction & Inference | 🔲 Pending |
| **6** | FastAPI Backend | 🔲 Pending |
| **7** | React + Three.js Frontend | 🔲 Pending |
| **8** | Integration, Optimisation & Deployment | 🔲 Pending |

---

## Quick Start

### Prerequisites

- Python 3.11+
- Git
- (Optional) CUDA-capable GPU for training

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/signmotionai.git
cd signmotionai
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS / WSL
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
# Install PyTorch first (select your CUDA version)
# CPU only:
pip install torch --index-url https://download.pytorch.org/whl/cpu

# CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Then install project dependencies:
pip install -r requirements-dev.txt
```

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env to set DATA_DIR and other paths
```

### 5. Verify the Setup

```bash
# Run the config loader smoke test
python -c "from src.utils.config import ConfigLoader; c = ConfigLoader.load(); print(c)"

# Run the test suite
pytest tests/ -v
```

---

## Project Structure

```
signmotionai/
├── configs/                    # YAML configuration files
│   ├── base.yaml               # Primary config (all defaults)
│   └── model/
│       ├── generator.yaml      # Generator architecture variants
│       ├── motion_codec.yaml   # RVQ codec parameters
│       └── motion_decoder.yaml # Motion decoder configuration
│
├── src/                        # Python source code
│   ├── __init__.py
│   ├── constants.py            # Project-wide constants
│   ├── types.py                # Shared type definitions
│   ├── data/                   # Dataset and DataLoader (Phase 2)
│   ├── models/
│   │   ├── motion_codec/       # RVQ interface (Phase 2–3)
│   │   ├── generator/          # Text→Token Transformer (Phase 3)
│   │   └── motion_decoder/     # Token→SMPL-X (Phase 5)
│   ├── training/               # Training loops and utilities (Phase 4)
│   ├── inference/              # Inference pipeline (Phase 5)
│   ├── api/                    # FastAPI service (Phase 6)
│   ├── evaluation/             # Quantitative metrics (Phase 4+)
│   └── utils/
│       ├── config.py           # ConfigLoader (YAML + env vars + Pydantic)
│       └── logging.py          # Structured logging
│
├── tests/
│   ├── conftest.py             # Shared fixtures
│   ├── unit/                   # Unit tests (fast, no I/O)
│   └── integration/            # Integration tests (disk / network)
│
├── notebooks/
│   ├── 00_project_setup.ipynb  # Colab environment setup
│   └── 01_data_exploration.ipynb
│
├── scripts/                    # Training and utility scripts
├── docker/                     # Dockerfiles and compose
├── frontend/                   # React + R3F (Phase 7)
│
├── .gitignore
├── .env.example
├── pyproject.toml              # Tool configuration (black, isort, pytest, mypy)
├── requirements.txt
├── requirements-dev.txt
└── Makefile
```

---

## Development Workflow

### Running Tests

```bash
# Unit tests only (fast)
make test

# With coverage report
make test-cov

# All tests
make test-all
```

### Code Quality

```bash
# Format code
make format

# Run linters
make lint

# Type checking
make type-check
```

### TensorBoard (Phase 4+)

```bash
make tensorboard
# → Open http://localhost:6006
```

---

## Google Colab Workflow

Training is performed on Google Colab (GPU). Mount Google Drive and override paths:

```python
from google.colab import drive
drive.mount('/content/drive')

import os
os.environ['DATA_RAW_DIR']    = '/content/drive/MyDrive/signmotionai/data/raw'
os.environ['CHECKPOINT_DIR']  = '/content/drive/MyDrive/signmotionai/checkpoints'
os.environ['TENSORBOARD_DIR'] = '/content/drive/MyDrive/signmotionai/logs/tensorboard'

# Clone repo and install
!git clone https://github.com/YOUR_USERNAME/signmotionai.git
%cd signmotionai
!pip install -r requirements.txt

# Start training (Phase 4)
%run scripts/train.py
```

---

## Configuration System

All configuration lives in YAML files. Override any value with environment variables:

```bash
# Override training batch size
export TRAINING_BATCH_SIZE=64  # (if wired in config)

# Override data path
export DATA_RAW_DIR=/my/custom/data/path

# Load config in Python
from src.utils.config import ConfigLoader
config = ConfigLoader.load()         # loads configs/base.yaml + env overrides
config = ConfigLoader.load(
    overrides={"training": {"learning_rate": 5e-5}}
)
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| ML Framework | PyTorch |
| Text Encoder | Hugging Face Transformers |
| Data | Pandas, NumPy |
| Metrics | Scikit-learn |
| Backend API | FastAPI + Uvicorn |
| Config | Pydantic + PyYAML |
| Frontend | React + Vite + Three.js + React Three Fiber |
| Containers | Docker + Docker Compose |
| Testing | pytest |
| Monitoring | TensorBoard |

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

Dataset: **Motion-S: Text-to-Sign Motion Generation** (Kaggle).
Body Model: **SMPL-X** by Max Planck Institute for Intelligent Systems.
Motion Capture: **MoCapade** by Meshcapade.
