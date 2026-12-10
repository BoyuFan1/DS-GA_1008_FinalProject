# Smoke test: epoch 0 of `configs/vicreg.yaml`, fp32 vs bf16 (2026-12-10)

Code at `db49193`. RTX 4090 (24 GB), torch 2.11.0+cu128, Windows 11, seed 0, W&B offline.
Each run is the real 30-epoch config (same LR schedule: 101 warmup updates of 1500), stopped
after epoch 0's validation and checkpoint. Same seed, so both runs see the same samples and
the same input noise; the only difference is precision.

```bash
PYTHONUTF8=1 WANDB_MODE=offline THE_WELL_DATA_DIR=D:/data/the_well JEPA_CKPT_DIR=<scratch> \
python -m physics_jepa.train_jepa configs/vicreg.yaml train.amp=null train.report_every=10 train.run_name=smoke-fp32
# same with train.amp=bf16 train.run_name=smoke-bf16
```

| | fp32 | bf16 (encoder/predictor autocast, loss fp32) |
|---|---|---|
| micro-steps/s (median, batch 8) | 2.30 | 2.66 |
| training time, epoch 0 (1618 micro-batches, 50 updates) | 12.3 min | 10.9 min |
| validation + checkpoint (1776 windows) | 1.2 min | 1.2 min |
| peak memory allocated (torch) | 12.31 GB | 7.35 GB |
| peak memory used (nvidia-smi) | 16.7 GiB | 11.1 GiB |
| GPU utilization, median of 1 s samples | 99 % | 98 % |
| time waiting for the DataLoader (median) | 0.04 % | 0.05 % |
| val loss after epoch 0 | 11.6424 | 11.6432 |

Train loss terms, bf16 vs fp32, over 162 matched windows of 10 micro-steps
(relative difference |bf16 - fp32| / fp32):

| term | batches 0-299: median / max | 300-799 | 800-1617 |
|---|---|---|---|
| total loss | 0.00 % / 0.01 % | 0.00 % / 0.01 % | 0.01 % / 0.01 % |
| repr (prediction) | 0.00 % / 0.04 % | 0.01 % / 0.04 % | 0.02 % / 0.07 % |
| std (VICReg variance) | 0.00 % / 0.01 % | 0.01 % / 0.04 % | 0.03 % / 0.16 % |
| cov (VICReg covariance) | 0.06 % / 0.14 % | 0.09 % / 0.28 % | 0.13 % / 0.39 % |

The data loader is not the bottleneck (the GPU is busy ~98 % of the time). The difference
grows slowly with training (cov term: 0.06 % -> 0.13 % median); only epoch 0 was measured.
