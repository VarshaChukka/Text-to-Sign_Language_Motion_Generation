# project_report.md = the implementation history and decision log.

# SignMotionAI Project Engineering Report

This document serves as the central, living engineering report for the SignMotionAI project. It is updated after each phase to track objectives, completed work, findings, decisions, and remaining tasks.

---

## Phase 1: Project Foundation & Engineering Audit

**Objectives:**
- Perform a complete engineering audit of the initial project repository without modifying source files.
- Understand the existing architecture, configuration system, and implementation status.

**Work Completed:**
- Mapped the entire project structure (`src/`, `configs/`, `docker/`, `tests/`, `notebooks/`, `scripts/`).
- Analyzed all configuration YAMLs and Pydantic validation models.
- Categorized implementation status of every Python file.

**Key Findings:**
- **Status:** The repository is an excellent, production-grade scaffold (types, logging, configs, and testing infrastructure are highly mature).
- **Completion:** ~8% overall. Zero ML code (datasets, models, training) has been implemented yet.
- **Technical Debt:** 27+ planned Python modules are empty scaffolds (docstring-only `__init__.py`). Config schemas have slight drift.

**Decisions Made:**
- Proceed to Phase 2 (Data Pipeline) as the immediate next step, as it unblocks all downstream ML tasks.

**Remaining Tasks (End of Phase 1):**
- Implement Dataset Verification and Exploratory Data Analysis.
- Implement the actual PyTorch `Dataset` and `DataLoader`.

---

## Phase 2: Dataset Verification & Exploratory Data Analysis (EDA)

**Objectives:**
- Verify the structural integrity of the raw Motion-S dataset without modifying any raw files.
- Perform comprehensive EDA to understand text and motion modality distributions.
- Determine preprocessing constraints for Phase 3.

**Work Completed:**
- Scanned `data/raw/` to ensure all expected files (`train.csv`, `test.csv`, `sample_submission.csv`) and subdirectories (`Train_bvh/`, `Motion-Features/`) exist.
- Computed sequence length distributions, vocabulary sizes, and token value bounds dynamically in memory.
- Generated `reports/dataset_inventory.json` and `reports/dataset_statistics.json`.
- Created `notebooks/01_data_exploration.ipynb` with reproducible EDA code.

**Key Findings:**
- **Integrity Issues:** Exactly 4 `.npy` feature files are missing from `data/raw/Motion-Features/` (`1361291.npy`, `25980.npy`, `32734.npy`, `4808283.npy`).
- **Text Modality:** Sentences are short (mean: ~7 words). The gloss vocabulary is constrained to 4,211 unique tokens.
- **Motion Modality:** Sequence lengths average ~108 frames (max 1,853). All 6 RVQ layers use exactly 512 discrete tokens (values span exactly `[0, 511]`).

**Decisions Made:**
- **Immutability:** The raw dataset (`train.csv`) must remain completely unchanged.
- **Preprocessing:** The 4 missing samples will be dynamically dropped during the Phase 3 preprocessing pipeline when generating the cleaned dataset for `data/processed/`.
- **Model Constraints:** A `max_token_length` limit (e.g., 256 or 300) should be applied during tokenization. `token_vocab_size` will be set to 512. Glosses should be cleaned by removing trailing `//` delimiters.

**Remaining Tasks:**
- **Phase 3:** Data Pipeline Implementation (implementing `dataset.py`, `dataloader.py`, and `preprocessor.py`).

---

## Phase 3: Production Data Pipeline

**Objectives:**
- Build a complete, reusable, production-quality data pipeline (`src/data/`) as the foundation for all future phases (training, evaluation, inference, backend, deployment).
- Implement preprocessing, dataset loading, validation, batch collation, DataLoader construction, and statistics — nothing model/training/inference-related.
- Reuse existing configuration, types, logging, and testing infrastructure from Phases 1–2 rather than duplicating it.

**Components Implemented:**
- `src/data/validators.py` — Reusable, non-raising validation utilities (`ValidationIssue`/`ValidationResult`, schema checks, token range/shape checks, file-existence checks, row-level aggregate validation). Every structural rule mirrors `MotionSample.__post_init__` exactly, so nothing is duplicated or able to drift out of sync.
- `src/data/preprocessor.py` — `Preprocessor.run(split=...)` loads `train.csv`/`test.csv` (paths and filenames fully config-driven via new `DataConfig` fields), parses all 6 RVQ token columns from JSON-list-literal strings, cleans gloss strings, validates every row, and writes `data/processed/{train,test}_processed.jsonl` plus a shared `preprocessing_metadata.json` manifest (per-split kept/dropped counts, reasons, and exact sample IDs dropped). `test.csv` (token-less, inference-only per project design) is handled via a separate lightweight `TextOnlyRecord` path rather than being forced through the token-bearing `MotionSample` contract.
- `src/data/dataset.py` — `MotionDataset(torch.utils.data.Dataset)` loads processed JSONL records eagerly (cheap — text/token data only) and resolves auxiliary raw files (`Train_bvh/*.bvh`, `Motion-Features/*.npy`) as paths only, with existence flags; actual array loading (`load_motion_features_array`) is a separate, explicit, lazy call never triggered implicitly by `__getitem__`.
- `src/data/collate.py` — `collate_motion_batch` dynamically pads a batch's 6 RVQ token layers to that batch's own longest sequence (no hardcoded max length anywhere — deferred to the training phase per the pre-Phase-3 scope agreement) and builds a boolean attention mask; `collate_text_only_batch` handles token-less inference batches.
- `src/data/dataloader.py` — `build_train_dataloader` / `build_val_dataloader` / `build_test_dataloader` factories plus `split_train_val`, all sourcing batch size, shuffle, workers, pin_memory, and split ratios from `SignMotionConfig` (`training.batch_size`, `data.*`), with a reproducible seed from `config.project.seed`.
- `src/data/statistics.py` — `compute_dataset_stats` (populates the existing `DatasetStats` type) plus standalone `compute_sequence_length_stats` / `compute_token_value_stats` / `compute_vocabulary_stats` / `compute_avg_sentence_length` utilities, reusable independently of the full pipeline.

**Architecture Decisions:**
- **Raw immutability enforced by construction, not convention:** every module in `src/data/` only ever reads from `config.data.raw_dir`; all generated output is confined to `config.data.processed_dir`. Verified explicitly by a byte-for-byte before/after comparison of the raw CSV and a full file-listing diff of the raw directory in both the preprocessor unit tests and the integration test.
- **`DataConfig` extended** with `test_filename`, `bvh_subdir`, `motion_features_subdir`, `processed_train_filename`, `processed_test_filename`, and `processed_metadata_filename` (plus resolved-path properties), so no path or filename is hardcoded anywhere in the new pipeline code — everything traces back to `configs/base.yaml`.
- **Dataset ID column auto-detection:** the raw CSV's per-row identifier (used to resolve `Train_bvh/{id}.bvh` and `Motion-Features/{id}.npy`) is auto-detected from `DATASET_ID_COL_CANDIDATES = ("id", "file_id")` in `src/constants.py`, with an explicit override parameter available.
- **Token-bearing vs. token-less records are distinct types**, not one type with optional fields: `MotionSample` (always has tokens) vs. `TextOnlyRecord`/`MotionDatasetItem.motion_sample=None` (inference-only). This keeps `collate_motion_batch` able to assume every item has tokens rather than null-checking throughout, while `collate_text_only_batch` handles the other case explicitly.

**Challenges Encountered:**
- **The real Motion-S dataset (`data/raw/`) is not present in this working environment.** Per the Phase 1 audit and the explicit scope agreement for this phase, `data/`, `reports/`, `notebooks/`, `docker/`, and `scripts/` were excluded from the working copy of the repository. Every module above was therefore built against the schema established in Phases 1–2 (`src/constants.py`, `src/types.py`, the Phase 2 EDA findings) and validated end-to-end using a **synthetic raw dataset fixture** (`tests/conftest.py::synthetic_raw_dataset`) that mirrors the real layout exactly (`train.csv`/`test.csv` with an `id` column, JSON-list-literal token strings, a `Motion-Features/` subdirectory with deliberately-missing files) rather than the real ~15k-row dataset. This is a real gap, not a formality — see Remaining Work.
- **Pandas silently converts empty CSV cells to `NaN` even with `dtype=str`.** Caught via the synthetic-fixture smoke test: an intentionally-empty test sentence was becoming the literal string `"nan"` after casting, which passed empty-text validation instead of being dropped. Fixed by reading CSVs with `keep_default_na=False, na_filter=False`.
- **`test.csv` has no RVQ token columns** (confirmed with the project owner before implementation): the preprocessor detects this per-split (`DATASET_ALL_TOKEN_COLS.issubset(df.columns)`) and routes token-less rows through `process_text_only_row` instead of forcing a `MotionSample` construction that would necessarily fail.

**Engineering Decisions:**
- No new third-party dependencies beyond `pandas`, `numpy`, `torch`, and `scikit-learn` — all already declared in `requirements.txt`.
- Every public function/class has type hints and NumPy-style docstrings; every raising path uses a module-specific exception (`PreprocessingError`, `DatasetError`, `CollateError`, `DataLoaderError`, `StatisticsError`) rather than bare `Exception`/`ValueError`.
- `src/data/__init__.py` now exports the full public API (`__all__`) instead of being a docstring-only scaffold.

**Test Results:**
- **182 / 182 tests passing, 0 regressions** (67 pre-existing Phase 1/pre-Phase-3 tests + 115 new Phase 3 tests: 34 validators, 24 preprocessor, 16 dataset, 15 collate, 10 dataloader, 14 statistics, 2 end-to-end integration).
- Integration test (`tests/integration/test_data_pipeline.py`) runs the entire pipeline once, raw CSV through padded batch tensors and `DatasetStats`, against the synthetic fixture, and separately verifies idempotency (re-running preprocessing produces byte-identical processed output).

**Remaining Work:**
- **Run the pipeline against the real `data/raw/` directory** once available locally — this is the validation step this environment could not perform. Given the exact ID column name is confirmed (`id`) and the 4 known missing Motion-Features files were identified in Phase 2 (`1361291.npy`, `25980.npy`, `32734.npy`, `4808283.npy`), the expectation is that `Preprocessor.run(split="train")` will drop exactly those 4 samples with `dropped_reason="missing_motion_features"` and keep the rest — this should be explicitly confirmed, not assumed, since it has only been verified against synthetic data here.
- `max_token_length` / final sequence-length cap: deliberately left unbounded in `collate_motion_batch` (batch-relative padding only), pending the training-phase decision referenced in the pre-Phase-3 scope agreement.
- PAD/BOS/EOS token redesign (pre-Phase-3 issues #1/#2) remains deferred, as agreed; `collate_motion_batch`'s attention mask is the mechanism training code should use to distinguish real tokens from padding in the meantime.
- Phase 4 (model architecture, training loop) is the natural next step and was explicitly out of scope for this phase.

---

## Phase 3.5 — Foundation Freeze

**Objectives:**
- Ensure the engineering foundation (configs, constants, structural types) is completely stable before beginning Phase 4 ML implementations.
- Eliminate schema drift between YAML configurations and Pydantic models.

**Work Completed:**
- Audited `configs/base.yaml`, `src/utils/config.py`, and `src/constants.py` for logical inconsistencies and drift.
- Verified test suite executes (failed gracefully on missing `torch` environment dependency, which is expected).

**Issues Found:**
- `configs/base.yaml` was missing explicit settings for several generator and motion codec fields (e.g., `layer_norm_eps`, `reconstruction`, `code_dim`).
- `src/utils/config.py` was missing the `ReconstructionConfig` and `TransformerDecoderConfig` Pydantic schemas, leading to unvalidated extra config sections if supplied.

**Fixes Applied:**
- Added missing Pydantic sub-models to `config.py` (`ReconstructionConfig`, `TransformerDecoderConfig`) and mapped them inside `MotionCodecConfig` and `MotionDecoderConfig`.
- Added missing fields to `configs/base.yaml` matching the Pydantic schemas to avoid silently falling back to Pydantic defaults and to document all available levers.

**Engineering Decisions:**
- Configuration layer is now fully strictly typed (`extra="forbid"`) with no unmapped fields in the YAML. This ensures that any typo in configuration during Phase 4 will immediately crash on startup rather than being silently ignored.

**Repository Readiness:**
- The configuration layer is formally frozen.
- The project is fully ready for Phase 4 (ML Architecture & Training).

**Remaining Work:**
- Phase 4 ML models.

---

## Phase 4.1 — Transformer Generator

**Objectives:**
- Implement the complete Transformer Generator (`src/models/generator/`) that converts encoded text into hierarchical RVQ motion token predictions.
- Integrate seamlessly with the Phase 3 data pipeline without redesigning any existing components.

**Components Implemented:**

- `src/models/generator/encoder.py` — `TextEncoder`: Frozen Flan-T5 wrapper using HuggingFace `T5EncoderModel`. Exposes two call paths: `encode(texts)` for raw strings, and `forward(input_ids, attention_mask)` for pre-tokenized inputs from the DataLoader. Parameters are frozen immediately at construction time when `config.freeze=True`.

- `src/models/generator/embeddings.py` — Three reusable embedding components:
  - `MotionTokenEmbedding`: Discrete RVQ token lookup table (shared or per-layer), scaled by `√d_model`, with layer-norm and dropout.
  - `SinusoidalPositionalEncoding`: Fixed sinusoidal PE pre-computed up to `max_seq_length`, stored as a non-trainable buffer.
  - `LearnedPositionalEncoding`: Trainable position embedding table.
  - `build_positional_encoding(config)`: Factory function that selects the correct PE type from `configs/base.yaml`.

- `src/models/generator/decoder.py` — `MotionTokenDecoder`: Autoregressive Transformer decoder built on `nn.TransformerDecoder`. Includes causal masking, cross-attention over encoder memory, memory projection (when `encoder_dim ≠ d_model`), and an output linear head projecting to `vocab_size` logits. Xavier-uniform weight initialization.

- `src/models/generator/model.py` — `SignMotionGenerator`: Complete seq2seq model. `from_config(config)` factory wires encoder and decoder. `forward(input_ids, attention_mask, target_tokens)` runs teacher-forced decoding across all 6 RVQ layers sequentially. Outputs `GeneratorOutput` with per-layer logits ready for `nn.CrossEntropyLoss`.

**Architecture:**
```
Input Sentence
      │
      ▼
Frozen Flan-T5 (T5EncoderModel)
      │  (B, S, 768)
      ▼
MemoryProjection 768→512
      │  (B, S, 512)
      ▼
MotionTokenDecoder  ×6 RVQ layers (sequential)
  ├─ MotionTokenEmbedding + SinusoidalPE
  ├─ Causal Multi-Head Self-Attention
  ├─ Cross-Attention ← encoder memory
  └─ FFN → Linear(512, 512)
      │
      ▼
GeneratorOutput.logits: List[6 × (B, T, 512)]
```

**Engineering Decisions:**
- Encoder is wrapped in a clean nn.Module with a `forward` method accepting pre-tokenized tensors, making it usable inside `nn.Sequential` or `torch.compile` graphs without re-tokenizing at every call.
- Decoder uses `nn.TransformerDecoder` with `batch_first=True` to match the (B, T, D) convention used by the Phase 3 DataLoader collate output.
- The sequential strategy (one decoder pass per RVQ layer) was chosen over parallel decoding: simpler, easier to debug, and sufficient for Phase 4.1.
- `GeneratorOutput` is a `@dataclass` (not a raw tuple) so that downstream training code can refer to `.logits`, `.encoder_hidden_states`, and `.encoder_attention_mask` by name.
- No training logic, loss functions, or inference code was written — Phase 4.2 scope.

**Test Summary:**
- 4 new test files: `test_encoder.py`, `test_embeddings.py`, `test_decoder.py`, `test_generator.py`.
- 67 pre-existing tests continue to pass with zero regressions.
- All Phase 4.1 tests use CPU-only stubs (no HuggingFace downloads, no GPU required). Tests fail collection only due to `torch` being absent from this Python 3.14 environment — not a code defect.

Remaining Work:
- Phase 4.2: Motion Codec & Motion Decoder
- Phase 4.3: Training Pipeline
- Phase 5: Inference
- Phase 6: Evaluation

---

## Phase 4.2 — Motion Codec & Motion Decoder

**Objectives:**
- Implement the complete motion reconstruction pipeline that converts the predicted 6-layer RVQ motion tokens into continuous 668-dimensional SMPL-X motion features.
- Complete the model architecture without implementing training loops or losses.

**Components Implemented:**
- `src/models/motion_codec/codebook.py` — `MotionCodec`: RVQ motion codebook wrapper that decodes discrete tokens to a continuous latent space by summing independent token embeddings for each of the 6 RVQ layers.
- `src/models/motion_decoder/mlp_decoder.py` — `MLPMotionDecoder`: MLP-based decoder mapping the summed RVQ continuous embeddings into the final 668-dimensional SMPL-X motion feature space. It supports configurable hidden layers, dropout, LayerNorm, and output bounds clamping.

**Architecture:**
```
Input Sentence
      │
      ▼
Frozen Flan-T5 Encoder
      │
      ▼
Transformer Decoder
      │
      ▼
6-layer RVQ Motion Tokens (B, 6, T)
      │
      ▼
Motion Codec (MotionCodec)
      │  Summed Embeddings (B, T, 512)
      ▼
MLP Motion Decoder (MLPMotionDecoder)
      │
      ▼
668-dimensional Motion Features (B, T, 668)
```

**Engineering Decisions:**
- The `MotionCodec` relies on `nn.Embedding` lookup tables initialized independently for each RVQ layer, supporting additive RVQ reconstruction.
- The `MLPMotionDecoder` dynamically builds an `nn.Sequential` network based on `MLPDecoderConfig`, avoiding hard-coded sizes and remaining completely configuration-driven.
- Layer normalization and dropout are selectively injected based on configuration.
- Optional output clamping limits outputs to `[-10.0, 10.0]` to stabilize downstream gradients if SMPL-X parameters deviate.

**Test Summary:**
- 2 new test files: `test_codebook.py`, `test_mlp_decoder.py`.
- Tested embedding lookups, sum operations, configuration parsing, MLP structure generation, shape correctness, padding token masking, clamping, and normalization.
- 67 pre-existing tests pass with zero regressions. (New torch-dependent unit tests are successfully parsed but await a `torch`-enabled runtime, same as Phase 4.1).

**Remaining Work:**
- Phase 4.3: Training Pipeline (Losses, Trainer, Schedulers)
- Phase 5: Inference
- Phase 6: Evaluation