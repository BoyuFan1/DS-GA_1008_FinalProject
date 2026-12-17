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

## Baselines, seeds 0-2 (A6 of `docs/report_analysis_spec.md`)

Seeds 1 and 2 of No reg., SIGReg and SVReg, run on the local RTX 4090 on Dec 16-17 with the same configs as their seed-0 runs
(`configs/noreg.yaml`, `configs/sigreg.yaml`, `configs/svreg.yaml`), `train.save_every=1`, all 15 epochs in one go, by
`checkpoints/a6_baseline_seeds_queue.sh` (same commands as above with `<method>`: noreg | sigreg | svreg). No run failed
or needed a resume. Values at each method's frozen epoch (its seed-0 best, chosen on Dec 12), read from `probe.json`;
pooled RankMe from `collapse.json` in the same folder.

| method | epoch | seed | linear | kNN | mean | RankMe pooled |
|---|---|---|---|---|---|---|
| No reg. | 8 | 0 | 0.3150 | 0.2670 | 0.2910 | 29.2 |
| | | 1 | 0.3888 | 0.4230 | 0.4059 | 23.5 |
| | | 2 | 0.3736 | 0.3931 | 0.3834 | 43.2 |
| | | **mean ± std** | **0.3591 ± 0.0390** | **0.3610 ± 0.0828** | **0.3601 ± 0.0609** | |
| SIGReg | 10 | 0 | 0.2415 | 0.3639 | 0.3027 | 2.1 |
| | | 1 | 0.3824 | 0.5369 | 0.4597 | 1.8 |
| | | 2 | 0.2433 | 0.3931 | 0.3182 | 1.9 |
| | | **mean ± std** | **0.2891 ± 0.0808** | **0.4313 ± 0.0926** | **0.3602 ± 0.0865** | |
| SVReg | 15 | 0 | 0.2553 | 0.5381 | 0.3967 | 8.2 |
| | | 1 | 0.3072 | 0.4924 | 0.3998 | 8.9 |
| | | 2 | 0.2618 | 0.4893 | 0.3756 | 8.5 |
| | | **mean ± std** | **0.2748 ± 0.0283** | **0.5066 ± 0.0273** | **0.3907 ± 0.0132** | |

Folders: seed 0 `results/noreg-ep8/seed0`, `results/sigreg-ep10/seed0`, `results/svreg/seed0`; seeds 1-2
`results/<method>-ep<E>-local/seed<k>`. Per-epoch tables: `results/epoch_curve-local-seed<k>.md`.

### Reading

- Every baseline seed is worse than every seed of Ours and VICReg at the fixed epochs: the best baseline seed is
  No reg. seed 0 (0.2910); the worst seeds of Ours and VICReg are 0.2748 and 0.2807. Mean over seeds: Ours 0.2619,
  VICReg 0.2652, No reg. 0.3601, SIGReg 0.3602, SVReg 0.3907.
- Seed 0 understated the gap for No reg. and SIGReg: seed 0 was the best of the three for both (No reg. 0.2910 vs
  0.4059 / 0.3834; SIGReg 0.3027 vs 0.4597 / 0.3182). The seed-0 numbers of Table 1 are therefore not representative
  for these two; quote the mean ± std column.
- SIGReg's pooled representation is collapsed in all three seeds (pooled RankMe 1.8-2.1 of 128), and it is the least
  stable method over seeds (std 0.087; seed 1 is the outlier, seeds 0 and 2 are close).
- SVReg is the most stable baseline (std 0.013) and has the worst kNN in every seed (0.49-0.54).
- These are fixed-epoch numbers; we did not re-select epochs per seed for the baselines.

### Compute (seeds 1, 2; from `results/compute_table.md`)

| run | GPU | mixed precision | train hours | peak memory allocated (GB) |
|---|---|---|---|---|
| sigreg seed 1 | RTX 4090 | bf16 | 3.91 | 7.60 |
| svreg seed 1 | RTX 4090 | bf16 | 2.64 | 7.35 |
| noreg seed 1 | RTX 4090 | bf16 | 2.72 | 7.35 |
| sigreg seed 2 | RTX 4090 | bf16 | 2.59 | 7.60 |
| svreg seed 2 | RTX 4090 | bf16 | 2.50 | 7.35 |
| noreg seed 2 | RTX 4090 | bf16 | 2.54 | 7.35 |

SIGReg seed 1 took longer because the A3b statistics export (`scripts/export_stats.py`) shared the GPU with it for about
2 hours (2.85 -> 0.87 steps/s while both ran). Total: 16.9 GPU h of training plus about 4.1 GPU h of per-epoch evaluation.
