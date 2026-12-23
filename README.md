# Empirical Investigation of Vision Architectures for High-Cardinality Fine-Grained Ancient Chinese Ideograph Classification on OBWX

> Companion code for the paper *"Empirical Investigation of Vision Architectures for High-Cardinality Fine-Grained Ancient Chinese Ideograph Classification on OBWX"*.
> OBWX covers 74,047 ancient-ideograph glyph images across 6,650 classes from four historical periods (oracle bone, bronze, warring-states, small seal). This repository reproduces the paper's main experiments (§3–§4) and ships a fully isolated supplementary validation experiment package (`experiments/`, E1–E6).

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Experimental Environment](#experimental-environment)
  - [Hardware](#hardware)
  - [Software Dependencies](#software-dependencies)
  - [Key Environment Variables](#key-environment-variables)
  - [Training Protocol (paper Section 3, unified benchmark)](#training-protocol-paper-section-3-unified-benchmark)
  - [Config drift: config.yaml vs config_paper_table3.yaml](#config-drift-configyaml-vs-config_paper_table3yaml)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Execution Steps](#execution-steps)
  - [Step 1 — Environment Setup](#step-1--environment-setup)
  - [Step 2 — Data Preprocessing](#step-2--data-preprocessing)
  - [Step 3 — Benchmark Training](#step-3--benchmark-training)
  - [Step 4 — Multi-seed Experiments](#step-4--multi-seed-experiments)
  - [Step 5 — Error-structure & Noise-robustness Analysis](#step-5--error-structure--noise-robustness-analysis)
  - [Step 6 — Output Locations](#step-6--output-locations)
  - [Step 7 — Supplementary Validation Experiments (E1–E6)](#step-7--supplementary-validation-experiments-e1e6)
- [Important Rules & Notes](#important-rules--notes)
- [Suggested One-shot Reproduction Flow](#suggested-one-shot-reproduction-flow)
- [Citation](#citation)
- [License](#license)

---

## Overview

OBWX is a large-scale benchmark for classifying ancient Chinese ideographs (古文字) into 6,650 character classes spanning four historical periods. The codebase provides:

- A reproducible preprocessing pipeline (white-background/black-foreground normalization, dedup, long-tail augmentation, 70/15/15 split).
- A unified training entry point (`training/benchmark.py`) covering 24 registered models, with 14 reported as the main baselines across five architectural families.
- Multi-seed training with paired statistics (ground truth in `tools_multiseed.py`; §4.7, Table 11, Fig. 11).
- Error-structure analysis (frequency-band performance, Top-10 confusing ideograph pairs; §4.4) and controlled noise-robustness evaluation (§4.5).
- An **isolated supplementary validation experiment package** (`experiments/`): E1 cluster bootstrap, E2 leakage audit, E3 long-tail ablation, E4 linear-head sensitivity, E5 few-shot/leave-one-out, E6 architecture-specific HPO sensitivity.

All commands are run from the project root `OBWX/`.

---

## Dataset

- **OBWX** collects ancient-ideograph glyph images from four historical periods (oracle bone, bronze, warring-states, small seal): **74,047 images across 6,650 classes** (paper count).
- Raw data is placed in `data/obwx_raw/`, with one subdirectory per class.
- Running `data/preprocess.py` produces `data/obwx_processed/` containing the `train/`, `val/`, `test/` splits and `class_mapping.json` / `preprocess_stats.json`.

Processed-build statistics (`data/obwx_processed/preprocess_stats.json`, authoritative for the current build):

| Item | Count | Note |
|------|-------|------|
| Classes | 6,650 | `total_classes` |
| Training images | 118,359 | after offline augmentation to ≥ 15/class |
| Validation images | 9,540 | `classes_with_val = 3,447` |
| Test images | 12,582 written (+1 failed) | paper evaluation uses **12,583** samples (§4) |
| Classes fully in train (≤ 3 originals) | 3,203 | `classes_all_train` |
| Classes with test images | 3,447 | `classes_with_test` |

For the public archive see DOI [10.5281/zenodo.20037584](https://doi.org/10.5281/zenodo.20037584).

---

## Experimental Environment

### Hardware

| Item | Recommended | Notes |
|------|-------------|-------|
| GPU | NVIDIA GPU, CUDA 11.x/12.x, VRAM ≥ 16 GB | Large backbones (ViT-B/16, Swin, MaxViT, ConvNeXt family, etc.) benefit from ≥ 16 GB VRAM; reduce `batch_size` if VRAM is insufficient. Code auto-falls back to CPU when no CUDA device is present, but full 14-model training on CPU is impractical (a single model takes days). |
| CPU | ≥ 8 cores (64 threads on the training host) | Used for data preprocessing and (by default on Windows) single-process DataLoader. |
| RAM | ≥ 32 GB (256 GB on the training host) | Peak memory is high during preprocessing of 6,650 classes and 70k+ images. |
| Disk | ≥ 50 GB free | Raw data `data/obwx_raw` + processed `data/obwx_processed` + model weights. |

**Training host reported in the paper (Table 5):** Ubuntu 22.04 LTS, Intel Xeon Silver 4314 @ 2.40 GHz (64 threads), 256 GB RAM, 6 × NVIDIA RTX 4090, Python 3.x with PyTorch 2.0.0 / torchvision 0.15.0, CUDA 12.4 (driver 550.100). The latency column was timed separately in a single-process CPU session (Python 3.11.9, torch 2.4.1+cu121, torchvision 0.19.1+cu121, timm 1.0.26, 64 logical CPUs, thread count 32); the two software stacks must not be mixed.

> ⚠️ **If no GPU is available, `train.py` falls back to CPU.** The paper's results were obtained on GPU; do **not** run the full benchmark on CPU.

### Software Dependencies

Python ≥ 3.8 (required by PyTorch 2.x). Core dependencies are listed in `requirements.txt`:

```text
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.12            # ImageNet-pretrained backbones; install GitHub main for iFormer
albumentations>=1.3.0
opencv-python>=4.8.0
pillow>=10.0.0
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0           # paired t-tests, E1 cluster bootstrap, E2 pHash DCT
scikit-learn>=1.3.0
matplotlib>=3.7.0
tqdm>=4.65.0
pyyaml>=6.0
fvcore>=0.1.5           # FLOPs / MACs auditing (tools_unified_measure.py)
python-docx>=1.1.0      # Word manuscript / guide generation
# optional: ptflops (cross-check FLOPs in tools_probe_flops.py)
```

> **iFormer note:** iFormer was added to timm on the GitHub `main` branch and is absent from all PyPI releases (including 1.0.29). To train the iFormer-S baseline, install `pip install git+https://github.com/huggingface/pytorch-image-models.git` and verify with `python -c "import timm; print(timm.list_models('*iformer*'))"`; confirm the arch name matches `models/iformer_models.py`.

### Key Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `HF_ENDPOINT` | Mirror for downloading timm pretrained weights (reachable in China). Use `https://hf-mirror.com` | Official `huggingface.co` (may be unreachable) |
| `OBWX_FORCE_NUM_WORKERS` | Explicitly set DataLoader `num_workers` (overrides the Windows forced-0 behaviour), e.g. `8` | `0` on Windows; elsewhere from `config.yaml` `training.num_workers` |
| `OBWX_ALLOW_RANDOM_INIT` | Set to `1` to allow training to continue with random init if weight download fails (otherwise fail-fast) | Unset → missing weights abort with an error |
| `OBPREDS_DIR` / `OBWX_PREDS_DIR` | Directory holding the 14 `preds_*.json` files (E1 cluster bootstrap) | Auto-detected: directory with the most `preds_*.json` (typically `output/models/`) |
| `OBWX_CKPT_DIR` | Directory holding `best_*.pth` checkpoints (E4/E5/E6) | Auto-detected: directory with the most `best_*.pth` |
| `OBWX_PY` | Interpreter written into generated command lists | `python3` (set to `python` on Windows) |
| `OBWX_EXTRA_SCAN_ROOT` | Optional extra root for E2 external evidence scan | Project root only |

> All backbones use **ImageNet-pretrained weights** fetched by `timm`. If `hf.co` is unreachable, set `HF_ENDPOINT=https://hf-mirror.com` first (`export` on Linux/macOS, `set` on Windows).
> Note: `result_*.json` (result summaries) live in `output/results/`, while `preds_*.json` (per-sample predictions) live in `output/models/` — do not mix them.

### Training Protocol (paper Section 3, unified benchmark)

| Setting | Value |
|---------|-------|
| Input size | 224 × 224 |
| Pretraining | ImageNet |
| Batch size | 64 |
| Epochs | 80 |
| Seed | 42 (globally fixed); five seeds {42, 123, 2024, 7, 2026} in §4.7 |
| Optimizer | AdamW, `label_smoothing=0.1` |
| LR schedule | CosineWarmRestarts (`T_0=10, T_mult=2`) |
| Fine-tuning | 14 unified-protocol baselines use **full fine-tuning** (`freeze_strategy="full"`) |
| Head | `hidden_dims=[512, 256]`, `dropout_rates=[0.2, 0.1]`, activation `gelu` |
| Backbone LR scale | `lr_scale_backbone=1.0` (unified-protocol baselines) |

> Note: 5 legacy models keep their own tuned `lr_scale_backbone`; the **14 baselines** reported in the paper follow the unified protocol above.

### Config drift: `config.yaml` vs `config_paper_table3.yaml`

The repository root `config.yaml` retains legacy defaults (`lr_scale_backbone=0.1`, `hidden_dims=[512]`, `freeze_strategy="frozen"`) that **do not match** the paper's Table 3. The authoritative paper recipe is frozen in `experiments/config_paper_table3.yaml` (`lr_scale_backbone=1.0`, `hidden_dims=[512,256]`, `dropout=[0.2,0.1]`, `gelu`, `freeze_strategy="full"`, CosineWarmRestarts). All supplementary validation experiments load this file explicitly; the original training commands and root config are untouched. Never run an HPO/ablation against the root config — you would not be testing the paper recipe.

---

## Project Structure

```text
OBWX/
├── config.yaml              # Legacy root config (data paths, training hyper-params, augmentation, model config)
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── data/
│   ├── obwx_raw/           # Raw dataset (one subdir per class); OBWX.zip is the raw archive
│   ├── obwx_processed/     # Preprocess output: train/ val/ test/ + class_mapping.json + preprocess_stats.json
│   ├── dataset.py          # OBWXDataset + get_dataloaders() (unified augmentation, DDP, data-root guard)
│   └── preprocess.py       # Preprocessing & split (white-bg/black-fg normalization, dedup, long-tail aug, 70/15/15)
├── models/
│   ├── __init__.py         # Model registry (24 trainable classifiers)
│   ├── cnn_models.py / modern_cnns.py / transformer_models.py /
│   │   hybrid_models.py / lightweight_models.py / timm_models.py / iformer_models.py
├── training/
│   ├── benchmark.py        # Entry point: batch-train all/specified models, generate ranking & curves
│   ├── train.py            # Single-model training loop (DDP/DP, optimizer/scheduler, test eval)
│   ├── multi_seed.py       # Legacy multi-seed runner (kept; not the paper's data source)
│   ├── analyze_best.py     # Best-model error-structure analysis (bands / confusion pairs, §4.4)
│   └── complexity.py       # Parameter count / MACs statistics
├── utils/
│   ├── config.py           # Config loading + validate_processed_root() (data-root guard)
│   └── seed.py             # Global random-seed fixing (Python/NumPy/Torch/CUDA/cuDNN/worker)
├── experiments/            # ★ Isolated supplementary validation experiment package (E1–E6)
│   ├── README.md           # Full package documentation (isolation contract, commands, red lines)
│   ├── common.py           # Read-only asset access / isolated output / assertion guards
│   ├── config_paper_table3.yaml  # Paper Table 3 recipe, frozen (not the root config)
│   ├── training_hooks.py   # CB loss / linear head / decoupled / class-uniform sampler / train driver
│   ├── e1_cluster_bootstrap.py   # Head-cluster bootstrap (statistical dependence)
│   ├── e2_leakage_audit.py       # pHash/dHash leakage audit
│   ├── e3_longtail_ablation.py   # Four-arm long-tail ablation
│   ├── e4_head_sensitivity.py    # Linear-head sensitivity
│   ├── e5_fewshot_loo.py         # Few-shot / leave-one-out
│   ├── e6_hpo_sensitivity.py     # Architecture-specific HPO sensitivity
│   ├── isolation_guard.py  # Before/after snapshot verification (no changes to original assets)
│   ├── cli.py              # Unified CLI
│   └── output/             # All E1–E6 artifacts (generated at runtime)
├── output/
│   ├── models/             # Trained weights best_<safe_name>.pth + preds_*.json
│   ├── results/            # benchmark_summary.csv / detailed_results.json / result_<model>.json / validation_curves.png
│   ├── multiseed/          # tools_multiseed.py isolated outputs
│   └── logs/
├── tools_multiseed.py      # ★ Multi-seed runner (paper §4.7 / Table 11 / Fig. 11)
├── tools_dump_predictions.py / tools_analyze_preds_108.py   # Per-sample preds dump / derivation
├── tools_noise_robustness.py / tools_unified_measure.py / tools_bench_throughput.py
├── tools_make_fig*.py      # Figure rendering (600 dpi, Okabe-Ito palette)
└── tools_*.py              # Paper-writing / analysis aids (plotting, checks, manuscript edits)
```

---

## Installation

```bash
# create & activate a venv (recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install dependencies
pip install -r requirements.txt

# (optional) iFormer baseline needs timm from GitHub main
pip install git+https://github.com/huggingface/pytorch-image-models.git

# (optional) set weight mirror to avoid hf.co unreachable
export HF_ENDPOINT=https://hf-mirror.com     # Windows: set HF_ENDPOINT=https://hf-mirror.com
```

---

## Execution Steps

### Step 1 — Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export HF_ENDPOINT=https://hf-mirror.com     # Windows: set HF_ENDPOINT=https://hf-mirror.com
```

### Step 2 — Data Preprocessing

Place the raw data into `data/obwx_raw/` (if only `OBWX.zip` is available, unzip it first). Then run:

```bash
python data/preprocess.py
```

The script will:

1. Normalize every image to white-background/black-foreground (invert once if globally or corner-mean dark).
2. Deduplicate by two levels: filename-extension case and file content (md5) to prevent train/val/test leakage.
3. Split by class (see [Data-split Threshold](#42-data-split-threshold-must-match-the-paper)); offline geometric augmentation lifts small-sample classes to ≥ 15 images.
4. Output `data/obwx_processed/{train,val,test}/<class>/` plus `class_mapping.json` and `preprocess_stats.json`.

### Step 3 — Benchmark Training

```bash
# train all 24 registered models (already-trained ones are skipped automatically)
python training/benchmark.py

# train only specified models
python training/benchmark.py --models "EfficientNetV2-S" "MaxViT-T" "ConvNeXt-Tiny"

# force retrain all
python training/benchmark.py --retrain

# list all trainable models
python training/benchmark.py --list
```

- On launch it runs the **data-root guard** (`validate_processed_root`): verifies class count (6,650), test-class count (3,447), test-sample lower bound (≥12,000) and a spot-check for empty training files; mismatches abort immediately rather than silently training on a wrong build.
- After training, `output/results/` contains `benchmark_summary.csv`, `detailed_results.json`, `result_<model>.json` and `validation_curves.png`.

### Step 4 — Multi-seed Experiments

The paper's multi-seed evidence (§4.7 / Table 11 / Fig. 11) comes from **`tools_multiseed.py`**, an isolated runner. The older `training/multi_seed.py` is kept for comparison only and is **not** the paper's data source — do not mix them.

```bash
# check which models are trainable
python tools_multiseed.py --list

# smoke test (CPU-friendly, touches nothing): 1 epoch, 30 classes
python tools_multiseed.py --seeds 123 --models "MobileNetV3-Large" --epochs 1 --max-classes 30

# full run: all 14 paper baselines × new seeds {123, 2024} (GPU required)
python tools_multiseed.py --seeds 123 2024 --skip-existing \
    --models "EfficientNetV2-S" "MaxViT-T" "Swin Transformer" "PVTv2-B2" \
             "EfficientFormerV2-S" "EfficientNet-B3" "ViT-B/16" "InceptionNeXt-Small" \
             "ConvNeXt-V2-Tiny" "MobileNetV3-Large" "MobileViT-V2-S" "RepViT-M1.1" \
             "WideResNet-50" "ResNeXt-50"

# aggregate only (no training)
python tools_multiseed.py --seeds 123 2024 --aggregate-only
```

- Seed 42 is the published baseline and is reused, not retrained. All new artifacts go to `output/multiseed/`; before/after md5 snapshots (`assert_isolated()`) guarantee the original `output/models/` and `output/results/` are untouched.
- `spread_pp = max − min` across seeds is the direct evidence for ranking stability.

### Step 5 — Error-structure & Noise-robustness Analysis

```bash
# per-sample prediction dump on the training machine (feeds §4.4 tables 7–8 / figs 7–8)
python tools_dump_predictions.py --ckpt-dir "<ckpt dir>" --out-dir "<out dir>"
# copy the whole output dir back and verify the SPLIT.txt md5 fingerprint, then derive locally:
python tools_analyze_preds_108.py              # → output/results/error_structure_108.json

# noise robustness (§4.5); use --device cuda on the training machine for paper numbers
python tools_noise_robustness.py --device cuda
python tools_noise_derive_20261011.py
python tools_make_fig10_noise.py

# legacy cross-check (needs local inference)
python training/analyze_best.py --model "MaxViT-T" --no-figures
```

### Step 6 — Output Locations

| Artifact | Path |
|----------|------|
| Weights | `output/models/best_<safe_name>.pth` |
| Per-sample predictions | `output/models/preds_<model>.json` |
| Summary ranking | `output/results/benchmark_summary.csv` |
| Detailed results | `output/results/detailed_results.json`, `output/results/result_<model>.json` |
| Validation curves | `output/results/validation_curves.png` |
| Error structure | `output/results/error_structure_108.json` |
| Multi-seed summary | `output/multiseed/multiseed_summary.{json,csv}` |
| Class mapping | `data/obwx_processed/class_mapping.json` |
| Preprocess stats | `data/obwx_processed/preprocess_stats.json` |
| Supplementary validation experiments | `experiments/output/{e1..e6}/` |

### Step 7 — Supplementary Validation Experiments (E1–E6)

A fully isolated package comprising six supplementary validation studies. It only writes to `experiments/output/` — the original code, commands, data and results are never modified. See `experiments/README.md` for the full contract.

```bash
# 0) establish the isolation baseline once
python -m experiments.isolation_guard --snapshot
python -m experiments.isolation_guard --verify          # PASS = zero changes

# E1 · head-cluster bootstrap (statistical dependence, CPU, no training)
python -m experiments.e1_cluster_bootstrap --B 2000 --seed 42

# E2 · pHash/dHash leakage audit (CPU, read-only)
python -m experiments.e2_leakage_audit                  # full cross-split screen

# E3 · four-arm long-tail ablation (GPU)
python -m experiments.e3_longtail_ablation --arm A2 --model EfficientNetV2-S --epochs 40

# E4 · linear-head sensitivity (GPU)
python -m experiments.e4_head_sensitivity --model EfficientNetV2-S --epochs 80 --seed 42

# E5 · few-shot / leave-one-out (GPU)
python -m experiments.e5_fewshot_loo --full-pipeline --model EfficientNetV2-S --epochs 80 --seed 42

# E6 · architecture-specific HPO sensitivity
python -m experiments.e6_hpo_sensitivity --grid-report                 # CPU: generate commands
bash experiments/output/e6/commands_screening.txt                     # GPU: 40ep screening
python -m experiments.e6_hpo_sensitivity --select-top2
python -m experiments.e6_hpo_sensitivity --confirm
bash experiments/output/e6/commands_confirmation.txt                  # GPU: 3seed × 80ep
python -m experiments.e6_hpo_sensitivity --summarize

# verify again after all experiments
python -m experiments.isolation_guard --verify
```

> ⚠️ **Red lines:** every number used in the paper must come from the authors' training-machine result files; local CPU measurements (E1 statistics, E2 hit counts, E4 pilot, E5 split counts) are methodology checks only. 40-epoch screening numbers never enter the paper; five-seed stability does not substitute for HPO sensitivity; E-experiment numbers go into separate sensitivity analyses, not the main tables.

---

## Important Rules & Notes

### 4.1 Random Seed & Determinism

- Global seed `random_seed: 42` (`config.yaml`), fixed uniformly across Python / NumPy / Torch / CUDA / cuDNN by `utils/seed.py:set_seed()`.
- `torch.backends.cudnn.deterministic=True`, `benchmark=False`, and `use_deterministic_algorithms` is enabled where feasible.
- DataLoader workers are seeded independently via `worker_init_fn` using `base_seed(42) + worker_id`.
- The paper's multi-seed experiments reset via `set_seed(seed)` before each run to ensure reproducibility.

### 4.2 Data-split Threshold (must match the paper)

- Classes with **original sample count ≤ 3**: the ENTIRE class goes to the training set (code in `preprocess.py` is `original_count <= 3`, inclusive of 3).
- Classes with ≥ 4 original samples: randomly split train/val/test by **70 / 15 / 15**; small-sample training sets are offline-augmented to ≥ 15 images; val/test use only original images with no augmentation.
- The paper states **"at most three"** — do NOT write "fewer than three".

### 4.3 Data Augmentation

- **Online augmentation (training set only)**: Resize 224×224 → random rotation ±5° (`p=0.3`, white-fill to avoid black borders) → brightness/contrast jitter ±10% (`p=0.3`) → **NO horizontal flip** (ideographs are orientation-sensitive) → ImageNet normalization.
- **Offline augmentation** (preprocess stage, only to fill small-sample classes): `LongestMaxSize(256)→Pad(256, white)→RandomCrop(224)` + `Affine(scale 0.98–1.02, translate 1%, rotate ±1°, shear ±0.5°, p=1.0)`; no flip, no normalization.
- **Validation/test**: Resize + ImageNet normalization only, no augmentation.

### 4.4 Windows & num_workers

- On Windows, `num_workers` is forced to `0` (to avoid multiprocessing spawn issues); use `OBWX_FORCE_NUM_WORKERS=N` to explicitly override and speed up data loading (often the bottleneck on GPU machines).
- If this variable is not set, the augmentation random sampling genuinely varies across seeds, so the §4.7 "stochastic augmentation draw" statement holds.

### 4.5 Fail-fast Guards

- `validate_processed_root()`: aborts immediately if data-root class count / test-class count / sample lower bound / empty files disagree.
- Weight download failure is fail-fast by default; set `OBWX_ALLOW_RANDOM_INIT=1` only if random-init fallback is intended (single-digit accuracy in early epochs is a symptom of random init).
- A corrupt image is auto-skipped to the next one inside `OBWXDataset.__getitem__`, so training is not interrupted.

### 4.6 Model Registry

- `models/__init__.py` registers **24** trainable classifiers; `training/benchmark.py:MODELS_CONFIG` gives each one's `freeze_strategy`, head, optimizer and scheduler.
- The paper's main experiment reports **14 baselines** (EffNetV2-S, MaxViT-T, Swin, PVTv2-B2, EffFormerV2-S, EfficientNet-B3, ViT-B/16, InceptionNeXt, ConvNeXt-V2, MobileNetV3-L, MobileViT-V2, RepViT, WideResNet-50, ResNeXt-50) across five families.
- Note: CMT was never included in timm and is replaced by PVTv2-B2; iFormer is only on timm `main`; CoAtNet-Tiny has no pretrained weights and was removed from the 14-model list.
- `tools_multiseed.py`'s internal `BASELINE14` differs from the paper list (it contains CoAtNet-Tiny, not EfficientNet-B3); always pass `--models` explicitly with the 14 paper names above.

### 4.7 Data Red Lines

- Do not measure accuracy or latency locally and write those numbers into the paper. The paper's accuracies come exclusively from the training-machine result files; the 14 latency values in Table 5 were all measured directly in a single dedicated CPU session (`output/results/latency_r1c7_train_machine.json`), with no estimated or GPU-extrapolated entry.
- ANOVA / Wilson intervals / McNemar–Holm / noise / frequency-band / complexity–latency analyses are all seed-42 based; do not recompute them over the five seeds.
- The `noise_robustness.json` E-B3 σ15/30/50 values are all 0.02% (a pipeline anomaly); the table numbers stay as reported and no architectural conclusion is drawn from them.

---

## Suggested One-shot Reproduction Flow

```bash
# 0) environment
pip install -r requirements.txt
export HF_ENDPOINT=https://hf-mirror.com

# 1) unpack raw data if only zip present
#    unzip data/OBWX.zip -d data/obwx_raw   (ensure data/obwx_raw/<class>/ structure)

# 2) preprocess
python data/preprocess.py

# 3) benchmark (14 baselines; explicit names — see §4.6)
python training/benchmark.py --models "EfficientNetV2-S" "MaxViT-T" "Swin Transformer" \
    "PVTv2-B2" "EfficientFormerV2-S" "EfficientNet-B3" "ViT-B/16" "InceptionNeXt-Small" \
    "ConvNeXt-V2-Tiny" "MobileNetV3-Large" "MobileViT-V2-S" "RepViT-M1.1" \
    "WideResNet-50" "ResNeXt-50"

# 4) per-sample predictions (training machine), verify SPLIT.txt fingerprint, then derive
python tools_dump_predictions.py --ckpt-dir "<ckpt dir>" --out-dir "<out dir>"
python tools_analyze_preds_108.py

# 5) multi-seed
python tools_multiseed.py --seeds 123 2024 --skip-existing --models <14 paper baselines>

# 6) analysis
python tools_noise_robustness.py --device cuda && python tools_noise_derive_20261011.py
python tools_unified_measure.py

# 7) isolated supplementary validation experiments (see experiments/README.md)
python -m experiments.isolation_guard --snapshot
python -m experiments.e1_cluster_bootstrap --B 2000 --seed 42
python -m experiments.e2_leakage_audit
python -m experiments.isolation_guard --verify
```

> The above covers all main experiments in paper §3–§4 and the six supplementary validation studies.

---

## Citation

If you use OBWX in your research, please cite the companion paper:

```bibtex
@misc{ge2026obwx,
  title        = {Empirical Investigation of Vision Architectures for High-Cardinality Fine-Grained Ancient Chinese Ideograph Classification on OBWX},
  author       = {Ge, Yanqiang and Yang, Zixu and Ge, Ziqi and Zhang, Zhan and Wang, Haoyu},
  year         = {2026},
  note         = {Dataset: 10.5281/zenodo.20037584}
}
```

> Replace the above BibTeX with the final citation once the paper is published. The OBWX dataset is archived at DOI [10.5281/zenodo.20037584](https://doi.org/10.5281/zenodo.20037584).

---

## License

Code is released under the MIT License (see `LICENSE` for details). The OBWX dataset is distributed under its own license terms; please consult the dataset documentation before redistribution.
