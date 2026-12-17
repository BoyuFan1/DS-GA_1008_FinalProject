# Compute accounting

Written by `scripts/compute_table.py` from each run's `metrics.jsonl` and the evaluation logs. **Every run used one local NVIDIA GeForce RTX 4090 (24 GB)**; none ran on NYU HPC.

## Training runs behind reported numbers

| method | seed | epochs | GPU | mixed precision | hours (logged) | hours incl. restarts | attempts | peak memory allocated (GB) |
|---|---|---|---|---|---|---|---|---|
| No reg. | 0 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.73 | 2.73 | 1 | 7.35 |
| VICReg | 0 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.78 | 2.78 | 1 | 7.35 |
| SIGReg | 0 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.62 | 2.62 | 1 | 7.60 |
| SVReg | 0 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.65 | 2.65 | 1 | 7.35 |
| Ours (pooled VC) | 0 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.76 | 2.76 | 3 | 7.35 |
| Ours (pooled VC) | 1 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.73 | 2.73 | 1 | 7.35 |
| VICReg | 1 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.57 | 2.57 | 1 | 7.35 |
| Ours (pooled VC) | 2 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.55 | 2.55 | 1 | 7.35 |
| VICReg | 2 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.54 | 2.54 | 1 | 7.35 |
| SIGReg | 1 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 3.91 | 3.91 | 1 | 7.60 |
| SVReg | 1 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.64 | 2.64 | 1 | 7.35 |
| No reg. | 1 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.72 | 2.72 | 1 | 7.35 |
| SIGReg | 2 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.59 | 2.59 | 1 | 7.60 |
| SVReg | 2 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.50 | 2.50 | 1 | 7.35 |
| No reg. | 2 | 15 | NVIDIA GeForce RTX 4090 | bf16 | 2.54 | 2.54 | 1 | 7.35 |

Ours seed 0 is one run: 6 epochs in the screening, then resumed to 15 on the same schedule (so it has several attempts; the stage-2 attempt of Dec 12 was cut by Windows Update reboots and resumed from its checkpoint, `criterion_queue.log` 10:41, so the idle hours in between are not GPU time). The seed-0 best epochs are checkpoints of these 15-epoch runs.

## Screening and totals

| item | runs | hours (logged) | hours incl. restarts |
|---|---|---|---|
| criterion screening, seed 0 (s1, s2, s3, s5, s6, s7; 6 epochs each, s1 continued to 15) | 6 | 8.81 | 8.82 |
| training, all of the above | 21 | 49.64 | **49.65** |
| per-epoch val evaluation (`scripts/epoch_curve.py`, 17 method-seed curves) | - | 10.12 | - |

GPU types seen in the logs: NVIDIA GeForce RTX 4090. Precision: bf16 autocast in training; every evaluation export runs in fp32 (`scripts/export_npz.py`). Not itemized: single exports and score.py runs of the pipeline (a few minutes each), the analysis exports of A3 (three encoders, about 5 min each), and CPU-only analysis. W&B holds the same per-run numbers (project of each run's config).
