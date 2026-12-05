# Normalization Statistics Verification (CPU only, no training)

Script: `tools/verify_normalization_stats.py`. Depends only on NumPy and h5py; it will not import PyTorch, modify the training script, load checkpoints, or download data.

## Place the Data

Put the existing HDF5 into the repository's `pdebench/data/`. That directory is ignored wholesale by `.gitignore`.

The default filename is `2D_rdb_NA_NA_1000.h5`; you can keep the original filename and specify it via `--data-path`.

The expected format: top-level simulation groups (e.g., `0000`), each containing `data` of shape `[T,H,W,3]` with channel order h/u/v. Standard experiments should use 21-frame data.

## Run from the Repository Root (PowerShell)

```powershell
python -B tools/verify_normalization_stats.py --self-test

python -B tools/verify_normalization_stats.py `
  --data-path "pdebench/data/2D_rdb_NA_NA_1000.h5" `
  --seed 0 --train-frac 0.9 `
  --t-start 0 --t-end 20 --t-step 1 `
  --output "pdebench/data/normalization_check.json"
```

If dependencies are missing, run in your project's Python environment: `python -m pip install numpy h5py`.
The report is written with exclusive access and never overwrites existing files; on reruns choose a new report name or omit `--output`.

When old results exist, put the output directory back into the repository and the script will automatically find all `train_stats.json` files. External files can also be passed explicitly (the flag can be repeated):

```powershell
python -B tools/verify_normalization_stats.py `
  --data-path "pdebench/data/your_filename.h5" `
  --stats-json "E:/old_results/ab_noise005_miniunet/train_stats.json" `
  --output "pdebench/data/normalization_check_with_saved_stats.json"
```

## Scope Consistent with the Original Training

The current script verifies only standard `split_mode=random`, `temporal_split=none` experiments.

1. Sort by the HDF5 top-level keys.
2. Convert the h channel at `t_start` to float32 and deduplicate by its full bytes; for each group, use the first-occurring simulation in sorted order.
3. Use `np.random.default_rng(seed).permutation(n_unique)`, preserving the original permutation order.
4. Use `max(1, int(round(train_frac * n_unique)))` training simulations.
5. Process the data in training-simulation order, then selected-time-frame order, then pixel C-order.
6. The statistics are computed over the entire `train_raw` **before** the validation set is carved out. Validation is not additionally removed; test and noise are not added.

The default parameters match the plain noise experiments in `docs/colab_ablation.md`: seed=0, train_frac=0.9, frames 0..20.
The training script's generic `t_end` default is 100; the docs pass 20 explicitly for 21-frame data, and the verification script defaults to 20.
If completed experiments used other seeds, training fractions, or time ranges, the original values must be passed via the arguments.

`--self-test` extracts the actual training script's loading function and the pre-training split/statistics statements in `main()`, then verifies on a small temporary HDF5: deduplication groups, representative simulations, train/test ID order, time frames, and exact matching of every raw pixel. The old statistics are compared bit-for-bit against the float32 reproduction; the fixed statistics are compared against float64 reference values. It covers duplicate simulations and three parameter combinations, and runs no training code.

## Low-Memory Computation Design

The script reads the selected training data in two passes, through HDF5 row chunks of `--chunk-rows 65536` pixels each by default.
Apart from the initial h-field bytes needed for deduplication, only the current data chunk and a few working arrays are kept; it never loads the entire HDF5, all time series, or full-size variance temporaries at once.

The original float32 results are reproduced with continuous row-by-row float32 accumulation, including the global float32 mean and the float32 population standard deviation of squared deviations (ddof=0). **Averaging per-chunk float32 means is not acceptable**, because it changes the rounding order and masks the very issues this tool verifies.
Each run first compares the chunked reproduction against the original whole-array `mean/std(axis=0)` on the current NumPy version; if they are not exactly identical, it stops rather than passing off an approximate result as the original algorithm's.

The float64 reference values are based on the same float32 input data as training, computed in two float64 passes for the mean, centered squared deviations, and standard deviation. If the original stored dtype is float64, it is converted to float32 first, matching the training loading logic.

## How to Interpret the Output

For each channel, the report gives the original float32 mean/std values, the float64 reference values, the absolute error, and the relative error (a ratio; multiply by 100 for a percentage).
When the mean is near zero, the relative error can be large or even undefined; prefer these instead:

- `mean_shift_in_reference_std`: the mean error expressed in units of the true standard deviation.
- `original_std_over_reference_std`: the ratio of the old standard deviation to the reference standard deviation.

The JSON also records environment versions, the training script's SHA256, the exact ordered simulation keys/group IDs, and the frame list, for easy cross-checking.
Parameter mismatches against old JSON files are listed explicitly; even when the parameters match, metadata alone cannot prove that exactly the same HDF5 or code was used.

Finding a numerical discrepancy does not automatically require retraining. First compare the real data against the old statistics, then judge whether channel loss weights, model rankings, or course-report conclusions are affected. For existing checkpoints, keep using the statistics saved at training time; **do not directly replace them with the new statistics and then evaluate old weights**.

## Real-Data Verification and Fix

On 2026-11-22, verification was run on the root-level `2D_rdb_NA_NA_.h5` (1000 unique simulations; a standard experiment selects 900 of them, 21 frames each). The old float32 means were `[0.116906263, 6.26227e-12, -5.37668e-13]` with standard deviations `[0.358301252, 0.0752186105, 0.0743913427]`; the float64 reference means were `[1.033820932, -1.36307e-17, -1.19264e-17]` with standard deviations `[0.122813809, 0.0817156148, 0.0810850559]`. The original report is saved in the ignored `pdebench/data/normalization_check_standard_sr_20261122_071800.json`.

The training script's `compute_normalization_stats` now computes the mean and centered variance in two float64 passes using fixed-size working blocks, without creating a full-size float64 data copy. The data range used for the statistics, the split, ddof=0, the checkpoint statistics saving, and the eval_only loading behavior are unchanged. The verification tool still reports both the old float32 algorithm and the float64 reference values, to make historical results easy to re-check.

Already-trained weights keep using their saved old statistics. New training runs use the fixed statistics; do not mix old trainings into the new statistics configuration via `--resume`. The synchronized upstream version also changes model alignment, evaluation metrics, and validation splitting, so later experimental differences cannot all be attributed to this normalization fix.

Exit codes: 0=success; 2=data not found; 1=data/computation/consistency verification failure.
