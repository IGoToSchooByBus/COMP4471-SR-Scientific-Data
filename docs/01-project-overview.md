# 01 · Project Goal

## Problem Definition

Scientific simulations (fluid dynamics, weather, earthquakes, etc.) produce **high-resolution 2D physical fields** that are expensive to store, transmit, and visualize.

This project investigates: **whether deep learning can reconstruct high-resolution scientific simulation data from low-resolution inputs**.

- This is a "Super-Resolution (SR)" task, but the target is **physical fields**, not natural images.
- It is fundamentally an **ill-posed inverse problem**: downsampling discards information, so one LR may correspond to multiple HRs, and the model must learn "fine-scale structure" during training.

## Goals

1. Build a reproducible SR training/evaluation pipeline.
2. Use multiple baselines (bicubic, 1-NN, linear interpolation, LR nearest-neighbor) to rigorously test whether deep learning (the U-Net family) really "learns anything".
3. Explore the impact of different design choices: downsampling method, loss function, model capacity, measurement noise, and extrapolation (parameter/temporal).
4. Evaluate quantitatively (PSNR/SSIM/MSE/MAE/MaxError, including per-channel) and qualitatively (error maps).

## Data: PDEBench 2D Shallow Water (radial dam break)

| Item | Value |
|---|---|
| Source | PDEBench benchmark (NeurIPS 2022) |
| Physics | Shallow water equations, circular dam-break simulation |
| Number of samples | **1000 (each simulation unique, differing in 2 parameters)**, train 900 / test 100 (random split) |
| Spatial resolution | 128 × 128 |
| Time steps | **21 frames** (one frame saved every 5 steps from t=0 to 100; multi-time-step training) |
| Channels | **3 (water height `h`, flow velocity `u`, `v`)** |
| Source of variation | **2 parameters: `dam_radius ∈ [0.3, 0.7]` × `inner_height ∈ [1.5, 2.5]`** |
| Numerical method | Clawpack/PyClaw, finite volume method (FVM) |

**Physical structure**: after the dam breaks, a ring of outward-propagating **shock fronts** forms — the sharpest, hardest-to-reconstruct structure in the field, and the core difficulty of this project.

## Method Overview

```
HR ground truth (128×128×3)
   │  Downsample (block-average or pointwise)
   ▼
LR input (32×32×3)
   │  bicubic upscale + model residual correction
   ▼
Prediction (128×128×3)
```

- **Model**: SRCNN, MiniUNet, UNet2d, UNet2d-wide (selected via `--model`).
- **Baselines**: bicubic; oracle (1-NN / linear interpolation, table lookup using ground-truth parameters); LR nearest-neighbor (non-parametric, using the noisy LR).
- **Loss**: L1 + gradient loss (Sobel).
- **Optimization**: Adam + ReduceLROnPlateau + early stopping.
- **Metrics**: MSE, PSNR (per-channel), SSIM, MAE, MaxError.

## Main Conclusions (see [04-progress](./04-progress.md))

1. U-Net (57.43 dB) far outperforms bicubic (37.13 dB), but **does not beat the "parameter-space linear interpolation" oracle (57.92 dB)**.
2. Under noise, LR nearest-neighbor beats all U-Nets, showing the noise-robustness advantage of non-parametric table lookup on this smooth data.
3. Under noise, the model capacity ranking reverses (the larger model overtakes when σ>0).
4. All evidence points to the same conclusion: this dataset (2 parameters, smooth) is too simple for deep learning; fields of higher complexity such as turbulence are needed to demonstrate the value of SR.
