# Colab Ablation Experiments (one experiment per cell)

Disconnection recovery: rerun Cell 1, then continue from the cell after the interrupted one (completed results are on Drive).

---

## Cell 1: Setup

```python
from google.colab import drive
drive.mount('/content/drive')
!cp '/content/drive/MyDrive/2D_rdb_NA_NA_1000.h5' /content/data.h5
!cp '/content/drive/MyDrive/train_unet_v2.py' /content/train_unet_v2.py
!pip install -q h5py scikit-image tqdm
```

## Cell 2: Noise 0.05

```python
!python -u train_unet_v2.py --data_path /content/data.h5 --model srcnn --batch_size 128 --epochs 60 --patience 10 --noise_std 0.05 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise005_srcnn

!python -u train_unet_v2.py --data_path /content/data.h5 --model miniunet --base 32 --batch_size 128 --epochs 60 --patience 10 --noise_std 0.05 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise005_miniunet

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 32 --batch_size 64 --epochs 60 --patience 10 --noise_std 0.05 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise005_unet2d

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 64 --batch_size 64 --epochs 60 --patience 10 --noise_std 0.05 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise005_unet2d_w
```

## Cell 3: Noise 0.1

```python
!python -u train_unet_v2.py --data_path /content/data.h5 --model srcnn --batch_size 128 --epochs 60 --patience 10 --noise_std 0.1 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise010_srcnn

!python -u train_unet_v2.py --data_path /content/data.h5 --model miniunet --base 32 --batch_size 128 --epochs 60 --patience 10 --noise_std 0.1 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise010_miniunet

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 32 --batch_size 64 --epochs 60 --patience 10 --noise_std 0.1 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise010_unet2d

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 64 --batch_size 64 --epochs 60 --patience 10 --noise_std 0.1 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise010_unet2d_w
```

## Cell 4: Noise 0.2

```python
!python -u train_unet_v2.py --data_path /content/data.h5 --model srcnn --batch_size 128 --epochs 60 --patience 10 --noise_std 0.2 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise020_srcnn

!python -u train_unet_v2.py --data_path /content/data.h5 --model miniunet --base 32 --batch_size 128 --epochs 60 --patience 10 --noise_std 0.2 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise020_miniunet

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 32 --batch_size 64 --epochs 60 --patience 10 --noise_std 0.2 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise020_unet2d

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 64 --batch_size 64 --epochs 60 --patience 10 --noise_std 0.2 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_noise020_unet2d_w
```

## Cell 5: Parameter Extrapolation (extreme, no noise)

```python
!python -u train_unet_v2.py --data_path /content/data.h5 --model srcnn --batch_size 128 --epochs 60 --patience 10 --split_mode extrapolate --train_radius_max 0.40 --test_radius_min 0.60 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_extrap_srcnn

!python -u train_unet_v2.py --data_path /content/data.h5 --model miniunet --base 32 --batch_size 128 --epochs 60 --patience 10 --split_mode extrapolate --train_radius_max 0.40 --test_radius_min 0.60 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_extrap_miniunet

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 32 --batch_size 64 --epochs 60 --patience 10 --split_mode extrapolate --train_radius_max 0.40 --test_radius_min 0.60 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_extrap_unet2d

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 64 --batch_size 64 --epochs 60 --patience 10 --split_mode extrapolate --train_radius_max 0.40 --test_radius_min 0.60 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_extrap_unet2d_w
```

## Cell 6: Temporal Extrapolation head (first 25% → last 75%, no noise)

```python
!python -u train_unet_v2.py --data_path /content/data.h5 --model srcnn --batch_size 128 --epochs 60 --patience 10 --temporal_split head --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_temphead_srcnn

!python -u train_unet_v2.py --data_path /content/data.h5 --model miniunet --base 32 --batch_size 128 --epochs 60 --patience 10 --temporal_split head --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_temphead_miniunet

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 32 --batch_size 64 --epochs 60 --patience 10 --temporal_split head --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_temphead_unet2d

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 64 --batch_size 64 --epochs 60 --patience 10 --temporal_split head --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_temphead_unet2d_w
```

## Cell 7: Temporal Extrapolation tail (last 25% → first 75%, no noise)

```python
!python -u train_unet_v2.py --data_path /content/data.h5 --model srcnn --batch_size 128 --epochs 60 --patience 10 --temporal_split tail --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_temptail_srcnn

!python -u train_unet_v2.py --data_path /content/data.h5 --model miniunet --base 32 --batch_size 128 --epochs 60 --patience 10 --temporal_split tail --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_temptail_miniunet

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 32 --batch_size 64 --epochs 60 --patience 10 --temporal_split tail --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_temptail_unet2d

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 64 --batch_size 64 --epochs 60 --patience 10 --temporal_split tail --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_temptail_unet2d_w
```

## Cell 8: Mixed (noise 0.1 + parameter extrapolation + temporal extrapolation)

```python
!python -u train_unet_v2.py --data_path /content/data.h5 --model srcnn --batch_size 128 --epochs 60 --patience 10 --noise_std 0.1 --split_mode extrapolate --train_radius_max 0.40 --test_radius_min 0.60 --temporal_split head --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_mixed_srcnn

!python -u train_unet_v2.py --data_path /content/data.h5 --model miniunet --base 32 --batch_size 128 --epochs 60 --patience 10 --noise_std 0.1 --split_mode extrapolate --train_radius_max 0.40 --test_radius_min 0.60 --temporal_split head --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_mixed_miniunet

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 32 --batch_size 64 --epochs 60 --patience 10 --noise_std 0.1 --split_mode extrapolate --train_radius_max 0.40 --test_radius_min 0.60 --temporal_split head --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_mixed_unet2d

!python -u train_unet_v2.py --data_path /content/data.h5 --model unet2d --base 64 --batch_size 64 --epochs 60 --patience 10 --noise_std 0.1 --split_mode extrapolate --train_radius_max 0.40 --test_radius_min 0.60 --temporal_split head --temporal_train_frac 0.25 --downsample pointwise --factor 4 --loss l1 --grad_loss_weight 0.5 --t_start 0 --t_end 20 --t_step 1 --out_dir /content/drive/MyDrive/ab_mixed_unet2d_w
```

---

## Disconnection Recovery

1. Rerun **Cell 1** (mount Drive + copy).
2. Continue from **the cell after the interrupted one** (completed results are on Drive; no need to rerun them).

## Notes

- batch: small models (srcnn/miniunet) 128, large models (unet2d) 64.
- Parameter extrapolation gap: train r≤0.40, test r≥0.60 (r∈[0.4,0.6] unused).
- Temporal extrapolation: 0.25 training frames / 0.75 test frames.
- Mixed: three factors combined (noise + parameter extrapolation + temporal extrapolation).
