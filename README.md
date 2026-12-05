# COMP4471 Project Files

**Deep Learning for Super-Resolution of Scientific Simulation Data**

- Team: LI Muzi (21435533), YEUNG Ho Yin (21042453)
- Course: COMP4471

## Handover Overview

👉 **Start with [`../PDEBench/PROJECT.md`](../PDEBench/PROJECT.md)**: a one-page summary (quick start, key results, data handover).

## Document Index

| Document | Content |
|---|---|
| [01 - Project Goals](./01-project-overview.md) | Problem definition, goals, data, method overview |
| [02 - Technical Explanation](./02-technical-explanation.md) | Data, pipeline, U-Net architecture, loss, optimizer, metrics |
| [03 - Future Directions](./03-future-directions.md) | Directions A/B/C/D/E and priorities |
| [04 - Current Progress](./04-progress.md) | Completed work, model comparison + noise ablation results, conclusions |
| [Colab Data Generation](./colab_regenerate.md) | Regenerate the 1000-sample, 3-channel dataset in Colab (reset version) |
| [Colab Training](./colab_training.md) | Run the full 4-model comparison in one pass on a paid GPU |
| [Colab Ablation](./colab_ablation.md) | Noise / parameter extrapolation / temporal extrapolation / combined (4 experiments × 4 models) |
Data: https://drive.google.com/file/d/1LUJn9pi8lpiMdJGrBJryhy4XN2XQEV47/view?usp=drive_link
new_result:https://drive.google.com/drive/folders/1KcVyAClD5SrFzcqHn9PzWVUbzyErlWbu?usp=drive_link
old_result:https://drive.google.com/drive/folders/18BqA8e2nXtrcBqJpqgHvQAtp-KRByWo9?usp=drive_link
## Key File Locations

| File | Path |
|---|---|
| Main training/evaluation script | `../PDEBench/pdebench/train_unet_v2.py` |
| Local baseline backfill | `../PDEBench/pdebench/run_eval.py` |
| Run 4 models in one pass | `../PDEBench/pdebench/run_experiments.py` |
| Handover overview | `../PDEBench/PROJECT.md` |
| Data (3-channel, 1000 samples) | `../PDEBench/pdebench/data/2D_rdb_NA_NA_.h5` |
| Ablation results | `../PDEBench/pdebench/ab_*/`, `outputs*/` |
| Proposal | `../COMP4471_Project_Proposal.pdf` |

## Parameter Reference (`train_unet_v2.py`)

### Data

| Parameter | Default | Description |
|---|---|---|
| `--data_path` | `data/2D_rdb_NA_NA.h5` | Path to the HDF5 data |
| `--t_start` | 0 | Starting time step |
| `--t_end` | 100 | Ending time step (inclusive). Use `--t_end 20` for the 21-frame data |
| `--t_step` | 1 | Time step interval (>1 reduces correlation between adjacent frames and cost) |
| `--noise_std` | 0.0 | Standard deviation σ of measurement noise added to the LR inputs (0 = none) |
| `--data_range` | None | R used to fix the PSNR scale (comparable across experiments; computed from the training set by default) |

### Downsampling

| Parameter | Default | Description |
|---|---|---|
| `--factor` | 4 | Downsampling factor (2 / 4 / 8) |
| `--downsample` | `block` | `block` = anti-aliased averaging; `pointwise` = point sampling (no anti-aliasing, highlights deep learning) |

### Splitting

| Parameter | Default | Description |
|---|---|---|
| `--train_frac` | 0.9 | Fraction of unique simulations used for training |
| `--split_mode` | `random` | `random` / `extrapolate` (train on small radii, test on large radii) / `middle` (train on both ends, test in the middle) |
| `--train_radius_max` | None | Radius threshold 1: for extrapolate, training uses radii ≤ this value; for middle, upper bound of the lower training band |
| `--test_radius_min` | None | Radius threshold 2: for extrapolate, testing uses radii ≥ this value; for middle, lower bound of the upper training band |
| `--temporal_split` | `none` | `none` / `head` (train on early frames, predict later ones) / `tail` (train on late frames, predict earlier ones) |
| `--temporal_train_frac` | 0.25 | Fraction of frames used for training under temporal split (0.25 = train on first 25% of frames, test on last 75%) |
| `--val_frac` | 0.1 | Fraction of the training set held out for validation |

### Model

| Parameter | Default | Description |
|---|---|---|
| `--model` | `miniunet` | `miniunet` (2-layer U-Net) / `unet2d` (4-layer) / `srcnn` (3-layer CNN) |
| `--base` | 32 | Channel count (width) of the first network layer |

### Training

| Parameter | Default | Description |
|---|---|---|
| `--batch_size` | 32 | Batch size (128 works for small models, 64 for large ones) |
| `--epochs` | 100 | Maximum number of epochs |
| `--lr` | 1e-3 | Learning rate |
| `--weight_decay` | 1e-4 | Adam weight decay |
| `--loss` | `mse` | `mse`(L2) / `l1` / `charbonnier` |
| `--grad_loss_weight` | 0.0 | Weight λ of the gradient (Sobel) loss (0 = disabled; 0.5 can sharpen shock waves) |
| `--seed` | 0 | Random seed (reproducible) |
| `--patience` | 15 | Early stopping: stop after this many epochs without improvement |
| `--lr_patience` | 5 | Patience for ReduceLROnPlateau |
| `--amp` / `--no-amp` | On | CUDA mixed precision (tensor cores, 1.5–2× faster); `--no-amp` falls back to pure FP32 |

### Execution

| Parameter | Default | Description |
|---|---|---|
| `--out_dir` | `outputs_unet_v2` | Output directory (results + checkpoints) |
| `--resume` | None | Resume training from a checkpoint |
| `--eval_only` | False | Skip training; load a checkpoint and evaluate only (baseline backfill) |
| `--skip_baselines` | False | Skip baseline computation during training (the 4 models in an experiment share one set of baselines; compute them only for the first model, then backfill once with `run_eval.py` at the end) |
| `--ckpt` | None | Checkpoint used for evaluation (default `out_dir/model_best.pt`) |
| `--ckpt_lean` | False | Do not store optimizer/scheduler state in checkpoints (~3× smaller files, faster writes to Drive; on resume the optimizer is rebuilt and the lr is reset) |
| `--num_workers` | Windows 0 / others 2 | Number of DataLoader worker processes (default 0 on Windows because spawn memory is expensive) |
| `--deterministic` | Off | Disables cudnn.benchmark and forces deterministic mode (slower but bitwise reproducible; default off = fast) |

### Common Commands

```bash
# Training (pointwise ×4 + L1 + gradient loss, 3-channel data)
python train_unet_v2.py --data_path data/2D_rdb_NA_NA_.h5 --model miniunet \
    --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 \
    --t_start 0 --t_end 20 --t_step 1 --out_dir outputs_miniunet

# Evaluation only (no retraining; recompute bicubic / 1-NN / linear interpolation / LR nearest neighbor / U-Net)
python train_unet_v2.py --eval_only --data_path data/2D_rdb_NA_NA_.h5 --out_dir outputs_miniunet
```

## Latest Results Summary (final version, after the pointwise alignment fix)

### Model Comparison (3 seeds, mean ± std)

| Model | PSNR | pooled_PSNR |
|---|---|---|
| SRCNN | 52.00 ± 0.19 | 52.58 ± 0.08 |
| MiniUNet | 58.29 ± 0.23 | 54.99 ± 0.20 |
| UNet2d | 57.75 ± 0.37 | 55.37 ± 0.29 |
| UNet2d wide | 58.95 ± 1.37 | 55.38 ± 1.06 |

The three U-Nets are statistically comparable (error bars overlap); SRCNN is clearly weaker (−6 dB). Pooled is ~3 dB lower than per-sample because the t=0 frame inflates the scores.

### Parameter Extrapolation (train r≤0.40 → test r≥0.60, the most critical one)

| Method | MSE | pooled PSNR |
|---|---|---|
| 1-NN / inv_dist (lookup table) | 0.0086 | 30.7 |
| Linear extrapolation (global/local) | 0.013~0.014 | 28.5~28.9 |
| LR nearest neighbor | 0.0072 | 31.5 |
| **U-Net (MiniUNet)** | 9.48e-5 | **50.31** |
| **Classical pipeline (parameter inversion + Clawpack)** | **8.97e-5** | **≈50.5** |

**U-Net beats the lookup-table baseline by 24 dB, but ties the physics-based classical pipeline** — deep learning does not surpass the physics-based method on extrapolation for this data.

### Temporal Extrapolation (MiniUNet)

| Direction | PSNR |
|---|---|
| head (early→late) | 44.49 |
| tail (late→early) | 47.65 |

Early→late is harder (the initial dam structure is unique).

### Noise Ablation (MiniUNet, σ=0.2 not run)

| σ=0 | σ=0.05 | σ=0.1 |
|---|---|---|
| 58.29 ± 0.23 | 45.67 | 41.28 |

### Combined (noise 0.1 + parameter extrapolation + temporal extrapolation)

MiniUNet: 28.95 dB (the hardest setting, yet still beats bicubic 24.07).

### Failure Mode (t=0 breaks the physics)

The U-Net's t=0 frame alone accounts for **78% of the MSE** (predicting nonzero u/v, violating the initial rest condition); the classical pipeline is inherently immune via physics — the U-Net's biggest failure mode is precisely the advantage the physics-based method gets at zero cost.

**Core Conclusions**:
1. **Model capacity**: the three U-Nets are comparable (~58 dB), SRCNN is weak, and the large model shows high variance.
2. **Extrapolation**: U-Net >> lookup-table baseline (+24 dB), but **≈ physics-based classical pipeline (tie at ~50.5 dB)**.
3. **Temporal**: early→late is harder.
4. **Failure mode**: t=0 accounts for 78% of the MSE; the physics-based method is immune.
5. **Key insight**: this smooth data is too easy for deep learning — classical physics-based methods tie with deep learning; deep learning's value can only manifest on fields of higher complexity (turbulence). See [04-progress.md](./docs/04-progress.md) for details.
