# Seeds 0-2: Ours (pooledvc-s4) vs VICReg, val probes

Val only (`score.py` without `--test`). mean = (linear + kNN) / 2. "± std" is the sample standard deviation
over the 3 seeds (n - 1 in the denominator). Every value is read from `probe.json` in the results folders listed below.

## Runs

| seed | where | code | results folders |
|---|---|---|---|
| 0 | local RTX 4090, Dec 10-12 | runs-v1 (VICReg); criterion-v0 (Ours: 6 epochs, then resumed to 15 on the same schedule) | `results/<method>-ep<E>/seed0/`, E = 15: `results/<method>/seed0/`; table `results/epoch_curve.md` |
| 1, 2 | local RTX 4090, Dec 15-16 (fallback for the HPC batch 1 of `docs/hpc_task.md`) | training code = tag `runs-v4` (no diff in `physics_jepa/` or `configs/`), all 15 epochs in one go | `results/<method>-ep<E>-local/seed<k>/`; tables `results/epoch_curve-local-seed<k>.md` |

All six runs were trained on the same GPU type, so hardware is not a variable in this table. The configs are unchanged
(`configs/pooledvc-s4.yaml`, `configs/vicreg.yaml`). The only overrides are the seed and `train.save_every=1`, which
changes nothing for epochs 2, 4, ..., 14 and 15.

Commands for seeds 1 and 2 (env: `THE_WELL_DATA_DIR`, `JEPA_CKPT_DIR` without "seed" in the path, `PYTHONPATH` = repo root):
```bash
python -m physics_jepa.train_jepa configs/<method>.yaml seed=<k> train.save_every=1   # <method>: pooledvc-s4 | vicreg
python scripts/epoch_curve.py --methods <method> --seed <k> --suffix local
```

## At the seed-0 best epoch (Ours 6, VICReg 8)

| method | epoch | seed | linear | kNN | mean |
|---|---|---|---|---|---|
| Ours (pooledvc-s4) | 6 | 0 | 0.2572 | 0.2717 | 0.2644 |
| | | 1 | 0.2263 | 0.2665 | 0.2464 |
| | | 2 | 0.2634 | 0.2861 | 0.2748 |
| | | **mean ± std** | **0.2490 ± 0.0199** | **0.2748 ± 0.0102** | **0.2619 ± 0.0144** |
| VICReg | 8 | 0 | 0.2834 | 0.2594 | 0.2714 |
| | | 1 | 0.2805 | 0.2067 | 0.2436 |
| | | 2 | 0.3003 | 0.2612 | 0.2807 |
| | | **mean ± std** | **0.2881 ± 0.0107** | **0.2424 ± 0.0310** | **0.2652 ± 0.0193** |

## Each seed's own best epoch (lowest val mean over epochs 2, 4, ..., 14, 15)

| method | seed | best epoch | linear | kNN | mean |
|---|---|---|---|---|---|
| Ours (pooledvc-s4) | 0 | 6 | 0.2572 | 0.2717 | 0.2644 |
| | 1 | 6 | 0.2263 | 0.2665 | 0.2464 |
| | 2 | 8 | 0.2558 | 0.2620 | 0.2589 |
| | **mean ± std** | | **0.2464 ± 0.0175** | **0.2667 ± 0.0049** | **0.2566 ± 0.0092** |
| VICReg | 0 | 8 | 0.2834 | 0.2594 | 0.2714 |
| | 1 | 10 | 0.2795 | 0.1864 | 0.2330 |
| | 2 | 8 | 0.3003 | 0.2612 | 0.2807 |
| | **mean ± std** | | **0.2877 ± 0.0111** | **0.2357 ± 0.0427** | **0.2617 ± 0.0253** |

Picking the best epoch on val and then reporting that same val number is optimistic. Use the fixed-epoch table above for the comparison.

## Reading

- At the fixed epochs, Ours has the lower val mean (0.2619 vs 0.2652), but the difference (0.003) is much smaller than
  either method's spread over seeds (std 0.014 and 0.019). With 3 seeds, Ours and VICReg are tied on the val mean.
- The split between the two probes is consistent across seeds. Ours has the lower linear MSE in all 3 seeds
  (0.249 vs 0.288 on average). VICReg has the lower kNN MSE in all 3 seeds (0.242 vs 0.275), and its kNN score varies the most across seeds (std 0.031).
- Ours peaks early (best epoch 6, 6, 8) and then degrades toward epoch 15 (mean at 15: 0.3565, 0.2971, 0.2852 for
  seeds 0, 1, 2). VICReg's best epoch is 8, 10, 8, and it degrades less (0.2850, 0.2361, 0.2981). See the per-seed tables.

## Compute (seeds 1, 2; from each run's `metrics.jsonl`)

| run | GPU | mixed precision | train hours | peak memory allocated (GB) |
|---|---|---|---|---|
| pooledvc-s4 seed 1 | RTX 4090 | bf16 | 2.73 | 7.35 |
| vicreg seed 1 | RTX 4090 | bf16 | 2.57 | 7.35 |
| pooledvc-s4 seed 2 | RTX 4090 | bf16 | 2.55 | 7.35 |
| vicreg seed 2 | RTX 4090 | bf16 | 2.54 | 7.35 |

The per-epoch val evaluation (`scripts/epoch_curve.py`, 8 epochs per run) took about 40 min per run on the same GPU.
Total: 10.4 GPU h of training plus about 2.7 GPU h of evaluation. No run crashed or needed a resume.
