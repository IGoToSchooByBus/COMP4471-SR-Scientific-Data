# 02 · Technical Explanation

## 1. Overall Pipeline

```
HR ground truth (128×128×C)   C = number of channels (1 or 3, auto-detected)
   │  Downsample (shrink)
   ▼
LR input (32×32×C)
   │  ① bicubic upscale back to 128×128
   │  ② U-Net predicts the "residual"
   │  ③ Add: pred = bicubic(LR) + U-Net(bicubic(LR))
   ▼
Prediction (128×128×C)
```

## 2. Data and Downsampling

### Raw Data
The HDF5 file `2D_rdb_NA_NA_.h5` stores, for each sample, `data` (shape `[21, 128, 128, 3]`, channels `h/u/v`) together with `grid/x`, `grid/y`, `grid/t`. The 21 frames (one frame saved every 5 steps from t=0 to 100) are used for multi-time-step training.

### Two Downsampling Methods
| Method | Procedure | Property |
|---|---|---|
| **block-average** | Average over 4×4 blocks (= average pooling) | Anti-aliased low-pass; the LR is "clean" and bicubic reconstructs it well |
| **pointwise** | `hr[::f, ::f]` strided sampling | No anti-aliasing → **aliasing artifacts**; bicubic reconstructs poorly, but deep learning can compensate |

**Key point**: block-average "filters out" the high frequencies, removing the hard part; pointwise lets the high frequencies "fold" into aliasing artifacts, making reconstruction much harder → highlighting the value of deep learning.

## 3. U-Net Architecture (MiniUNet)

A 2-level encoder–decoder with `base=32` and auto-detected channel count (1 or 3). `H×W×C` = height × width × channels. SRCNN, UNet2d, and UNet2d-wide are also available (`--model`).

```text
          Input LR_up (after bicubic upscaling)
               128 × 128 × C
                     │
         ┌───────────▼───────────┐
         │  enc1                 │   Conv3×3 (C → 32) + ReLU
         │  encoder level 1      │   Conv3×3 (32 → 32) + ReLU
         └───────────┬───────────┘
                     │  e1 = 128×128×32 ──────────────┐
         ┌───────────▼───────────┐                     │  ← skip connection
         │  MaxPool 2×2          │                     │    (copies e1 to the right)
         └───────────┬───────────┘                     │
                     │  64×64×32                       │
         ┌───────────▼───────────┐                     │
         │  enc2                 │   Conv3×3 (32 → 64) │
         │  encoder level 2      │   Conv3×3 (64 → 64) │
         └───────────┬───────────┘                     │
                     │  e2 = 64×64×64  (bottleneck)    │
         ┌───────────▼───────────┐                     │
         │  ConvTranspose2d      │   64→32, k=2×2, s=2 │
         └───────────┬───────────┘                     │
                     │  128×128×32                     │
                     ▼                                 ▼
                  concat  ←──────────(rejoined to e1)────────┘
                     │  128×128×64 (32+32)
         ┌───────────▼───────────┐
         │  dec2                 │   Conv3×3 (64 → 32) + ReLU
         │  decoder              │   Conv3×3 (32 → 32) + ReLU
         └───────────┬───────────┘
                     │  128×128×32
         ┌───────────▼───────────┐
         │  out                  │   Conv1×1 (32 → C)
         └───────────┬───────────┘
                     │
          Residual output 128 × 128 × C
```

**Three building blocks**:
- **Encoder (contracting)**: downsamples and increases channels, extracting abstract features.
- **Bottleneck**: smallest spatial size, largest receptive field.
- **Decoder (expanding)**: upsamples to restore resolution.

**skip connection (the soul of U-Net)**: sends the encoder's high-resolution details directly to the decoder. Downsampling loses detail (especially the positions of sharp edges); skip connections let the model reconstruct shock fronts precisely.

### Residual Learning
`pred = bicubic(LR) + model(bicubic(LR))`. bicubic is already close to the answer; the model only learns "small corrections" → faster, more stable convergence.

## 4. Normalization

Both LR and HR are standardized with the **training set** `mean/std`, and denormalized at evaluation. Rationale:
- The water height has a large DC offset (h channel mean≈0.117); after normalization the gradients are healthier.
- Computed only from the training set → prevents leakage.
- block-average is a linear operation, so using the same statistics for LR and HR is self-consistent.

## 5. Loss Functions

| Loss | Formula | Property |
|---|---|---|
| MSE (L2) | `mean((pred−hr)²)` | Optimal solution is the conditional mean `E[HR|LR]` → tends to blur |
| L1 (MAE) | `mean(|pred−hr|)` | Optimal solution is the median → preserves sharp edges |
| Charbonnier | `mean(√((pred−hr)²+ε²))` | A smoothed version of L1 |

### Gradient Loss
The Sobel operator computes "edge maps" to force the predicted edges ≈ the ground-truth edges:

```python
def sobel(x):            # Sobel edge operator (detects gradient magnitude)
    kx = [[-1,0,1],[-2,0,2],[-1,0,1]]   # detects vertical edges
    ky = transpose of kx                 # detects horizontal edges
    return sqrt(conv(x,kx)² + conv(x,ky)²)

gradient_loss = MSE(sobel(pred), sobel(hr)) / (mean of sobel(hr)²)   # normalization
loss = main_loss + λ * gradient_loss
```

- **Sobel**: a discrete differential operator that does "differencing + smoothing" at once, more noise-robust than a simple `[-1,1]`.
- **Why gradient loss**: MSE's conditional averaging smears sharp edges; gradient loss directly penalizes "edge mismatch", sharpening the shock fronts.
- **Normalization**: keeps the gradient loss from being numerically much larger than the pixel loss (otherwise λ is hard to tune).

## 6. Optimizer and Backprop

- **Backprop** (`loss.backward()`): uses the chain rule to compute the "gradient of the loss with respect to the weights" `∂L/∂W`.
- **Adam** (`optimizer.step()`): an optimizer that updates the weights using the gradients, combining momentum + adaptive learning rate.
- **ReduceLROnPlateau**: halves the lr when validation stagnates.
- **Early stopping**: stops after `patience` consecutive epochs without validation improvement.

> Clarification: "gradient" has two meanings — the backprop gradient is `∂L/∂W` (used to update the weights); the gradient-loss gradient is the image-space gradient `∇f` (describing edges). They are not the same.

## 7. Evaluation Metrics

| Metric | Meaning |
|---|---|
| MSE | Mean per-pixel squared error |
| PSNR | `10·log10(data_range² / MSE)`, higher is better |
| SSIM | Structural similarity (0–1) |
| MAE | Mean absolute error |
| **MaxError** | Maximum error per image (reflects the worst reconstruction at the shock front) |

## 8. Key Concepts

- **`E[HR|LR]`**: the conditional expectation = "the average of all possible HRs given LR". It is the optimal solution of MSE — the mathematical root of why MSE blurs.
- **bias-variance**: more data → lower variance (overfitting); this dataset is a "2-parameter family" (dam_radius × inner_height), and 1000 simulations already cover it densely, so adding samples has diminishing returns — add "diversity" instead (e.g., other PDEs).
