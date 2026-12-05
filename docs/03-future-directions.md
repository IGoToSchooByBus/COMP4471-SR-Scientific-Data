# 03 · Future Directions

Sorted by "value / cost"; items marked ✅ are already implemented.

## Direction A: Engineering (✅ Done)

| Item | Purpose |
|---|---|
| Reproducible seed | Identical results every run — a prerequisite for ablations |
| True residual learning `pred = bicubic + model(...)` | Faster convergence, easier training |
| Normalization | Healthy gradients, prevents leakage |
| validation + early stopping | Prevents overfitting, knows when to stop |
| checkpoint saving + resume/eval_only | No lost results, resumable training, evaluation-only mode |

## Direction B: Making the Task More Discriminative (✅ Done)

| Item | Purpose |
|---|---|
| pointwise downsampling (no anti-aliasing) | Creates aliasing, highlighting deep learning |
| L1 / gradient loss (Sobel) | Preserves sharp edges, lowers MaxError |
| Multiple scales ×2/×4/×8 | Supported via `--factor` |

## Direction C: Adding Networks (✅ Done)

| Item | Status |
|---|---|
| SRCNN | ✅ implemented + tested (51.03 dB, weakest) |
| MiniUNet | ✅ implemented + tested (57.43 dB, best under random split) |
| UNet2d (4 levels) | ✅ implemented + tested (57.33 dB) |
| UNet2d-wide (base64) | ✅ implemented + tested (56.08 dB) |
| FNO / EDSR / RCAN / SwinIR | ⏳ not done |

**Conclusion**: capacity overfits on clean data (the larger model is worse than MiniUNet), but overtakes under noise (see 04).

## Direction D: Adding Datasets (✅ Core part done)

| Item | Status |
|---|---|
| Multi-time-step (21 frames) | ✅ implemented |
| Measurement noise (`--noise_std`) | ✅ implemented + ablated (0.05/0.1/0.2) |
| Second parameter inner_height | ✅ implemented + generated (1000 simulations) |
| Multi-channel u/v (3 channels) | ✅ implemented + generated |
| Other PDEs (Navier–Stokes, reaction-diffusion) | ⏳ not done (requires downloading data) |

## Direction E: Evaluation and Extrapolation (✅ mostly done)

| Item | Status |
|---|---|
| Per-channel PSNR (h/u/v) | ✅ implemented |
| Zero-variance handling (t=0 u/v=0 → NaN skipped) | ✅ implemented |
| Group-level statistics (averaged per simulation) | ✅ implemented |
| Fixed data_range (comparable across experiments) | ✅ implemented (`--data_range`) |
| Parameter extrapolation (`--split_mode extrapolate`) | ✅ implemented (commands ready, results pending) |
| Temporal extrapolation (`--temporal_split head/tail`) | ✅ implemented (commands ready, results pending) |
| Strong baselines (1-NN / linear interpolation / LR nearest-neighbor) | ✅ implemented |
| Fourier loss / physics constraints | ⏳ not done |

## Priority Suggestions (Remaining Work)

1. **Finish the extrapolation experiments** (parameter extrapolation, temporal extrapolation, mixed) — commands in `colab_ablation.md`.
2. **Complete the noise curve** (σ=0.2, and LR_1NN at σ=0).
3. Other PDEs (turbulent NS) — best at demonstrating SR's value, but the workload equals a new project.
4. Fourier loss + physics constraints (advanced, optional).
