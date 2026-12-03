# Text-to-Sign Motion · Motion-S

![Motion-S — Language in motion. An abstract articulated skeleton against a sage-green circle.](assets/hero.svg)

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-435746?style=flat-square&logo=python&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-435746?style=flat-square&logo=pytorch&logoColor=white" />
  <img alt="Transformers" src="https://img.shields.io/badge/Transformers-78866B?style=flat-square" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-435746?style=flat-square&logo=fastapi&logoColor=white" />
  <img alt="React" src="https://img.shields.io/badge/React-78866B?style=flat-square&logo=react&logoColor=white" />
  <img alt="Three.js" src="https://img.shields.io/badge/Three.js-435746?style=flat-square&logo=threedotjs&logoColor=white" />
</p>

<p align="center"><a href="#overview">Overview</a> · <a href="#architecture">Architecture</a> · <a href="#training">Training</a> · <a href="#repository">Repository</a> · <a href="#getting-started">Getting started</a></p>

<a id="overview"></a>
![01 — A new dimension of communication: text to motion, human-centered AI, sequence learning and skeletal expression.](assets/01.svg)

Motion-S explores the intersection of natural language processing, deep learning and computer graphics to generate sign-language motion from written text. The project uses a Transformer-based sequence-to-sequence model to predict motion tokens, which are mapped to skeletal joint positions for 3D animation.

The motivation is to explore more accessible forms of digital communication through motion generation rather than static text alone. The project combines a modular machine-learning pipeline with a reported FastAPI, React and Three.js application stack.

![02 — Engineering toolkit: Python, PyTorch, Transformers, NLP, FastAPI, React, Three.js and Docker.](assets/02.svg)

<a id="architecture"></a>
![03 — Conceptual pipeline: written text, encoder, decoder, motion codec and 3D skeleton.](assets/03.svg)

### Model architecture

- **Encoder:** represents input text in a contextual sequence representation.
- **Decoder:** generates a sequence of motion tokens conditioned on the encoded text.
- **Embeddings and positional encoding:** represent discrete tokens and their sequence positions.
- **Attention:** enables the model to relate input text and generated motion sequences.
- **Motion representation:** codebook and motion decoder modules provide the bridge between discrete motion representations and skeletal movement.
- **Visualization:** the reported Three.js application maps predicted motion to skeletal joint positions.

This is a conceptual architecture based on the project description and visible module structure; exact tensor interfaces and serving routes depend on the implementation.

<a id="training"></a>
![04 — Learning the language of motion: data preparation, batch construction, generation, training and validation.](assets/04.svg)

### Data and training pipeline

The repository structure includes raw CSV datasets, BVH training motion and motion features, processed JSONL datasets, preprocessing metadata and dataset statistics reports. BVH is a hierarchical format for representing skeletal motion.

1. Inspect raw data and validate input records.
2. Preprocess text and motion representations; map tokens to vocabulary indices.
3. Construct datasets and batches through the dataset, dataloader and collation modules.
4. Train the encoder–decoder model using the configured training pipeline.
5. Store checkpoints and evaluate generated motion before visualization.

The project description reports padding motion sequences to **4,800 tokens** and a training tensor shape of **`[B, 4800, 513]`**, where `B` denotes batch size. The exact meaning of the final dimension and whether this shape represents logits or another tensor should be confirmed in the model implementation. No benchmark accuracy or latency is asserted here.

<a id="repository"></a>
![05 — Inside the repository](assets/05.svg)

```text
signmotionai/
├── checkpoints/
├── configs/
│   ├── base.yaml
│   └── model/
│       ├── generator.yaml
│       ├── motion_codec.yaml
│       └── motion_decoder.yaml
├── data/
│   ├── external/
│   ├── interim/
│   ├── processed/
│   │   ├── preprocessing_metadata.json
│   │   ├── train_processed.jsonl
│   │   └── test_processed.jsonl
│   └── raw/
│       ├── Motion-Features/
│       ├── Train_bvh/
│       ├── train.csv
│       ├── test.csv
│       └── sample_submission.csv
├── docker/
│   ├── docker-compose.yml
│   ├── Dockerfile.api
│   └── Dockerfile.train
├── docs/project_report.md
├── logs/
├── notebooks/
│   ├── 00_project_setup.ipynb
│   └── 01_data_exploration.ipynb
├── reports/
│   ├── dataset_inventory.json
│   └── dataset_statistics.json
├── scripts/
│   ├── preprocess.py
│   ├── train.py
│   └── README.md
├── src/
│   ├── api/
│   ├── data/
│   │   ├── collate.py
│   │   ├── dataloader.py
│   │   ├── dataset.py
│   │   ├── preprocessor.py
│   │   ├── statistics.py
│   │   └── validators.py
│   ├── evaluation/
│   ├── inference/
│   ├── models/
│   │   ├── generator/
│   │   │   ├── decoder.py
│   │   │   ├── embeddings.py
│   │   │   ├── encoder.py
│   │   │   └── model.py
│   │   ├── motion_codec/codebook.py
│   │   └── motion_decoder/
│   ├── training/
│   ├── utils/
│   ├── constants.py
│   └── types.py
├── tests/
│   ├── integration/test_data_pipeline.py
│   ├── unit/
│   └── conftest.py
├── .env.example
├── engineering_audit_report.md
├── Makefile
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

Tree abridged to omit caches, virtual environments and package initializers. The provided tree does not show React or Three.js source files or concrete API/inference entry points; those application capabilities are described from the project summary rather than verified here.

<a id="getting-started"></a>
![06 — Getting started](assets/06.svg)

From the repository root, create an isolated Python environment:

```bash
python -m venv .venv
```

Activate it on Windows CMD with `.venv\Scripts\activate`, or on macOS/Linux with `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

Review `configs/base.yaml`, the model YAML files and `.env.example`. Obtain the appropriate dataset and checkpoints separately if they are not included, respecting their licenses. Check `scripts/README.md` for the preprocessing and training arguments before running the scripts. GPU requirements, Python version and exact API startup commands depend on the local configuration.

![07 — Testing and contribution](assets/07.svg)

The visible test suite covers the data pipeline, codebook, collation, configuration, dataloaders, dataset, encoder, decoder, embeddings, generator, losses, MLP decoder, preprocessing, regression issues, schedulers, statistics, trainer, types and validators.

For a typical local test setup:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

Test results have not been verified. Contributions are welcome through focused issues and pull requests: describe the change, include reproducible steps, and add relevant tests. Avoid committing credentials, local environments, caches or large datasets and checkpoints without reviewing distribution rights.

![08 — Responsible accessibility](assets/08.svg)

Sign languages are distinct natural languages with their own grammar, spatial structure and non-manual expressions. Generating skeletal motion from text does not by itself establish linguistic accuracy or accessibility effectiveness. Evaluation with fluent signers, including Deaf community members, is important before real-world use. Motion-S should not be treated as a substitute for qualified interpreters in critical settings.

---

<p align="center"><em>Language in motion. Technology with a human purpose.</em></p>
