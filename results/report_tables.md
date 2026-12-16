# Report tables

Written by `scripts/make_report_tables.py` from `results/` (no hand-typed numbers). MSE of score.py's linear and kNN probes on z-scored alpha and zeta; mean = (linear + kNN) / 2; lower is better.

## Table 1: every method at its frozen best epoch (seed 0)

Val unless marked test. Best epoch = lowest val mean over the saved epochs, frozen on Dec 12 before any test run. RankMe on the val embeddings: pooled (the 128-d probe input) and per-position (every spatial position of the feature map). between share = pooled variance / per-position variance (`analysis.collapse.between_share`). Last column: val mean over the seeds that have this epoch (seeds 1-2 local runs).

| method | epoch | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | val mean | test mean | RankMe pooled | RankMe per-position | between share | val mean over seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random init | 0 | 0.4824 | 0.6862 | 0.5843 | 0.1446 | 0.6042 | 0.3744 | **0.4794** | - | 36.6 | 70.9 | 0.0180 | 0.4794 (n=1) |
| No reg. | 8 | 0.1198 | 0.5103 | 0.3150 | 0.2228 | 0.3113 | 0.2670 | **0.2910** | 0.30345 | 29.2 | 75.4 | 0.0074 | 0.2910 (n=1) |
| VICReg | 8 | 0.1415 | 0.4254 | 0.2834 | 0.1602 | 0.3587 | 0.2594 | **0.2714** | 0.30695 | 67.6 | 126.6 | 0.0052 | 0.2652 +- 0.0193 (n=3) |
| SIGReg | 10 | 0.1412 | 0.3417 | 0.2415 | 0.2748 | 0.4530 | 0.3639 | **0.3027** | 0.34540 | 2.1 | 4.6 | 0.0660 | 0.3027 (n=1) |
| SVReg | 15 | 0.1345 | 0.3760 | 0.2553 | 0.5492 | 0.5270 | 0.5381 | **0.3967** | 0.40090 | 8.2 | 16.4 | 0.0361 | 0.3967 (n=1) |
| Ours (pooled VC) | 6 | 0.1241 | 0.3903 | 0.2572 | 0.0918 | 0.4516 | 0.2717 | **0.2644** | 0.31305 | 56.9 | 100.0 | 0.0915 | 0.2619 +- 0.0144 (n=3) |

Random init: no training, so no test run. Test mean = (linear + kNN) / 2 from `results/test_table.md`.

## Table 2: Ours vs VICReg over seeds 0-2 (val; test seed 0 only)

Frozen epoch: the seed-0 best epoch (Ours 6, VICReg 8), the comparison to quote. Own best epoch: each seed's lowest val mean, which picks and reports on the same split and is therefore optimistic. mean +- sample std over seeds.

| method | epochs | linear | kNN | val mean | per seed (val mean) | test mean (seed 0, frozen epoch) |
|---|---|---|---|---|---|---|
| Ours (pooled VC) | frozen 6 | 0.2490 +- 0.0199 (n=3) | 0.2748 +- 0.0102 (n=3) | **0.2619 +- 0.0144 (n=3)** | 0.2644 / 0.2464 / 0.2748 | 0.31305 |
| Ours (pooled VC) | own best 6 / 6 / 8 | 0.2464 +- 0.0175 (n=3) | 0.2667 +- 0.0049 (n=3) | **0.2566 +- 0.0092 (n=3)** | 0.2644 / 0.2464 / 0.2589 | 0.31305 |
| VICReg | frozen 8 | 0.2881 +- 0.0107 (n=3) | 0.2424 +- 0.0310 (n=3) | **0.2652 +- 0.0193 (n=3)** | 0.2714 / 0.2436 / 0.2807 | 0.30695 |
| VICReg | own best 8 / 10 / 8 | 0.2877 +- 0.0111 (n=3) | 0.2357 +- 0.0427 (n=3) | **0.2617 +- 0.0253 (n=3)** | 0.2714 / 0.2330 / 0.2807 | 0.30695 |

## Table 3: 6-epoch screening of the criterion's variants (val, seed 0)

Each variant trained 6 epochs of the 15-epoch cosine schedule; VICReg at 6 epochs is its own checkpoint after 6 epochs (not retrained). token VICReg = std / cov coefficients of the per-position VICReg term; pooled var, pooled cov = the terms of our criterion on the pooled vectors (cov: covariance, corr: correlation; x = its weight); coeff = the criterion's overall weight; queue = pooled statistics over a queue of past batches (size) or the current batch only. Settings and the `based on` column are read from `configs/`.

| variant | token VICReg | pooled var | pooled cov | coeff | queue | based on | linear | kNN | val mean | RankMe pooled | between share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s4 | 40 / 2 | 1 | cov x 1 | 45 | off | final method; s1 with queue on (2048) -> off | 0.2572 | 0.2717 | **0.2644** | 56.9 | 0.0915 |
| s1 | 40 / 2 | 1 | cov x 1 | 45 | on (2048) | first variant: token VICReg kept, pooled terms added, with queue | 0.3012 | 0.3520 | **0.3266** | 22.9 | 0.1057 |
| s2 | off | 1 | cov x 1 | 45 | on (2048) | s1 with token 40 / 2 -> off | 0.3910 | 0.5473 | **0.4692** | 9.5 | 0.0283 |
| s3 | 40 / 2 | 1 | off | 45 | on (2048) | s1 with pooled_cov cov x 1 -> off | 0.3635 | 0.5352 | **0.4494** | 3.0 | 0.0266 |
| s5 | 40 / 2 | 1 | corr x 1 | 45 | on (2048) | s1 with pooled_cov cov x 1 -> corr x 1 | 0.4521 | 0.5831 | **0.5176** | 98.0 | 0.0008 |
| s6 | 40 / 2 | 1 | cov x 25 | 45 | on (2048) | s1 with pooled_cov cov x 1 -> cov x 25 | 0.3586 | 0.4894 | **0.4240** | 52.3 | 0.0649 |
| s7 | 40 / 2 | 1 | cov x 1 | 13.5 | on (2048) | s1 with coeff 45 -> 13.5 | 0.3282 | 0.4044 | **0.3663** | 30.1 | 0.0784 |
| VICReg (reference) | 40 / 2 | - | - | - | - | baseline at 6 epochs | 0.2842 | 0.2681 | **0.2762** | 64.7 | 0.0082 |
