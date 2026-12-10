# BasisCD: Learning a Shared Relational Basis for Unified Multi-Domain Change Detection

Official PyTorch implementation of the AAAI 2027 paper:

> **BasisCD: Learning a Shared Relational Basis for Unified Multi-Domain Change Detection**  
> Qing-Ling Shu, Wei Lu, Si-Bao Chen*  
> Anhui University, Hefei, China

## Overview

**BasisCD** is a relation-centric framework for *source-aware unified multi-domain remote sensing
change detection (CD)* across homogeneous optical, cross-platform (Optical--UAV), and cross-sensor
(Optical--NIR, Optical--SAR) benchmarks using a single model. Rather than directly 
sharing appearance-dependent discrepancy operators, BasisCD organizes bi-temporal evidence over
a shared relational basis.


## Repository Structure

```text
BasisCD-Clean/
├── models/
│   ├── __init__.py
│   └── model.py                      # BasisCD (RegNetY-800MF + DSBN + RPLCT + GRP)
├── tools/
│   ├── train_MCD.py                  # Stage 1: Unified multi-domain training with DSDO (200 epochs)
│   ├── SWP.py                        # Stage 2: Top-5 checkpoint weight averaging (SWA)
│   ├── train_MCD_finetune.py         # Stage 3: 10-epoch fine-tuning with 4-domain validation selection
│   └── test_MCD_SWA.py               # Evaluation (F1, IoU, Precision, Recall, Params, FLOPs, FPS/Latency)
├── dataset_MCD.py                    # Multi-domain dataset & mixed dataset loader
├── Transforms_MCD.py                 # Bi-temporal data augmentation & normalization
├── metric_tool.py                    # Confusion-matrix evaluation metrics
├── requirements.txt
└── README.md
```

## Installation

Python >= 3.8 and PyTorch >= 1.13 (`torchvision >= 0.14` for `RegNet_Y_800MF_Weights`) are recommended:

```bash
conda create -n basiscd python=3.9 -y
conda activate basiscd
pip install -r requirements.txt
```

## Dataset Preparation

Prepare the five benchmarks — **LEVIR-CD**, **WHU-CD**, **HTCD** (8:1:1 stratified split), **VisNIR-HCD**, and **XiongAn** — using the following directory structure for each dataset root:

```text
<DATASET_ROOT>/
├── train/
│   ├── A/            # Pre-temporal images
│   ├── B/            # Post-temporal images
│   ├── label/        # Binary change masks (0 / 255)
│   └── list/
│       └── train.txt # One image filename per line (optionally: filename,opt_flag,sar_flag)
├── val/              # (Required for LEVIR-CD, WHU-CD, HTCD, VisNIR-HCD; XiongAn has no official val split)
│   ├── A/
│   ├── B/
│   ├── label/
│   └── list/
│       └── val.txt
└── test/
    ├── A/
    ├── B/
    ├── label/
    └── list/
        └── test.txt
```

> **Note on `XiongAn` validation**: Checkpoint selection strictly uses the four-domain validation Avg. F1 over `(LEVIR, WHU, HT-CD, NIR)`. `XiongAn` only requires `train/` and `test/`; if an optional local `XiongAn/val` split is present, the training scripts log it for monitoring only and never use it for checkpoint selection.

## Training & Evaluation

All scripts can be executed directly from the repository root. Use `CUDA_VISIBLE_DEVICES` to select the target GPU (defaults to `"0"` if unset).

### 1. Unified Multi-Domain Training (200 epochs)

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_MCD.py \
    --datasets LEVIR WHU HT-CD NIR XiongAn \
    --dataset_roots \
        ./data/LEVIR-CD \
        ./data/WHU-CD \
        ./data/HTCD \
        ./data/VisNIR-HCD \
        ./data/XiongAn \
    --batch_size_per_domain 32 \
    --steps_per_epoch 200 \
    --max_epochs 200 \
    --lr 3e-4 \
    --seed 2023 \
    --savedir ./checkpoints/basiscd_main
```

Stage 1 maintains the Top-5 checkpoints (selected by 4-domain validation Avg. F1) and writes their exact manifest to `<savedir>/top5_checkpoints.json`. To reproduce multi-seed runs, launch with different `--seed` values and separate `--savedir` directories.

### 2. Top-5 Checkpoint Averaging (SWA)

```bash
python tools/SWP.py --result-dir ./checkpoints/basiscd_main
```

`SWP.py` reads the exact Top-5 list from `top5_checkpoints.json` (or verifies exactly 5 `epoch_*_avg_*.pth` files if no manifest is present) and saves the averaged weights to `<result-dir>/swa_best_model.pth`.

### 3. Fine-Tuning (10 epochs)

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_MCD_finetune.py \
    --datasets LEVIR WHU HT-CD NIR XiongAn \
    --dataset_roots \
        ./data/LEVIR-CD \
        ./data/WHU-CD \
        ./data/HTCD \
        ./data/VisNIR-HCD \
        ./data/XiongAn \
    --weights ./checkpoints/basiscd_main/swa_best_model.pth \
    --savedir ./checkpoints/basiscd_main/finetune \
    --lr 1e-5 \
    --max_epochs 10 \
    --seed 2333
```

> Note: `train_MCD_finetune.py` performs 10-epoch fine-tuning with horizontal-flip self-distillation (`self_kd_loss`), `RandomRotate90`, and domain sampling weights (`--sample_weights`), selecting the best checkpoint by four-domain validation Avg. F1.

### 4. Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python tools/test_MCD_SWA.py \
    --checkpoint ./checkpoints/basiscd_main/finetune/epoch_X_avg_Y.pth \
    --datasets LEVIR WHU HT-CD NIR XiongAn \
    --dataset_roots \
        ./data/LEVIR-CD \
        ./data/WHU-CD \
        ./data/HTCD \
        ./data/VisNIR-HCD \
        ./data/XiongAn
```

`test_MCD_SWA.py` maps each canonical domain name to its fixed route ID (`LEVIR: 0, WHU: 1, HT-CD: 2, NIR: 3, XiongAn: 4`), strictly validates checkpoint and five-domain test splits in accuracy mode (pass `--allow_partial` for subset evaluation or `--speed_only` for FLOPs/FPS benchmarking), and reports per-domain F1/IoU/Precision/Recall together with **Avg. F1**, **H-F1**, and **Min. F1**.



