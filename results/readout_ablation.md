# Readout headroom on val (A3 of docs/report_analysis_spec.md)

Written by `scripts/readout_ablation.py`. Same frozen encoders, four readouts of the 128 x 14 x 14 feature map, exported for train and val only (`scripts/export_readouts.py`, eval mode, fp32, no input noise) and scored with score.py's probes on **val** (z-scored labels; settings chosen on val as score.py does). Report-only: our submission uses gap, and no test number is produced. The gap rows reproduce the existing score.py val numbers of each encoder (asserted to 1e-4; the gap features are bit-identical to `export_npz.py --pool avg`). Seed 0.

| readout | what | d |
|---|---|---|
| gap | global average | 128 |
| mean+std | per-channel mean and std over the 196 positions | 256 |
| pool2x2 | 2 x 2 adaptive average pooling | 512 |
| pool2x2+std | pool2x2 and the std over each 2 x 2 block | 1024 |
| std only | check: the std half of mean+std alone (same d as gap) | 128 |

## Val mean of linear and kNN (each probe: mean of alpha and zeta)

| encoder | gap | mean+std | pool2x2 | pool2x2+std | std only |
|---|---|---|---|---|---|
| Random init | 0.4793 | 0.1471 | 0.4975 | 0.1708 | 0.1369 |
| VICReg ep 8 | 0.2714 | 0.2051 | 0.3546 | 0.2173 | 0.2810 |
| Ours (pooled VC) ep 6 | 0.2644 | 0.1552 | 0.2573 | 0.1563 | 0.1504 |

## Per probe and target

| encoder | readout | d | linear alpha | linear zeta | linear | ridge penalty | kNN alpha | kNN zeta | kNN | k |
|---|---|---|---|---|---|---|---|---|---|---|
| Random init | gap | 128 | 0.4824 | 0.6862 | 0.5843 | 10 | 0.1446 | 0.6042 | 0.3744 | 20 |
| Random init | mean+std | 256 | 0.0276 | 0.2554 | 0.1415 | 100 | 0.0421 | 0.2633 | 0.1527 | 10 |
| Random init | pool2x2 | 512 | 0.4022 | 0.6718 | 0.5370 | 10 | 0.2791 | 0.6370 | 0.4581 | 20 |
| Random init | pool2x2+std | 1024 | 0.0274 | 0.2187 | 0.1230 | 100 | 0.0724 | 0.3646 | 0.2185 | 20 |
| Random init | std only | 128 | 0.0299 | 0.2730 | 0.1515 | 100 | 0.0288 | 0.2160 | 0.1224 | 10 |
| VICReg ep 8 | gap | 128 | 0.1415 | 0.4254 | 0.2834 | 10 | 0.1602 | 0.3587 | 0.2594 | 20 |
| VICReg ep 8 | mean+std | 256 | 0.0961 | 0.3451 | 0.2206 | 100 | 0.1057 | 0.2736 | 0.1897 | 10 |
| VICReg ep 8 | pool2x2 | 512 | 0.1220 | 0.3833 | 0.2526 | 100 | 0.3269 | 0.5863 | 0.4566 | 10 |
| VICReg ep 8 | pool2x2+std | 1024 | 0.0858 | 0.2871 | 0.1865 | 100 | 0.1770 | 0.3194 | 0.2482 | 10 |
| VICReg ep 8 | std only | 128 | 0.2716 | 0.4214 | 0.3465 | 100 | 0.1469 | 0.2840 | 0.2155 | 10 |
| Ours (pooled VC) ep 6 | gap | 128 | 0.1241 | 0.3903 | 0.2572 | 10 | 0.0918 | 0.4516 | 0.2717 | 10 |
| Ours (pooled VC) ep 6 | mean+std | 256 | 0.0406 | 0.2840 | 0.1623 | 100 | 0.0527 | 0.2434 | 0.1481 | 10 |
| Ours (pooled VC) ep 6 | pool2x2 | 512 | 0.1160 | 0.3704 | 0.2432 | 100 | 0.1447 | 0.3980 | 0.2714 | 10 |
| Ours (pooled VC) ep 6 | pool2x2+std | 1024 | 0.0390 | 0.2387 | 0.1388 | 100 | 0.0707 | 0.2768 | 0.1738 | 20 |
| Ours (pooled VC) ep 6 | std only | 128 | 0.0528 | 0.3093 | 0.1810 | 100 | 0.0444 | 0.1952 | 0.1198 | 10 |

## Checks

- gap reproduces score.py's val numbers of each encoder (asserted, 1e-4); the mean half of mean+std is bit-identical to gap (asserted); `std only` is the other half, scored alone, so it has the same d (128) as gap.
- The ridge penalty picked on val is the largest of score.py's grid (100) for: mean+std, pool2x2, pool2x2+std, std only. Those linear probes may improve with stronger regularization than the grid allows.

## A3b: replication and controls

Written by `scripts/readout_controls.py` from one pass of `scripts/export_stats.py` (train and val only, fp32, eval mode, no input noise; no tokens saved). Every score is score.py's linear / kNN probe on val, z-scored labels, settings chosen on val. Readouts of the 128 x 14 x 14 feature map: gap = per-channel spatial mean (the submission's readout), mean+std = mean and population std per channel (d = 256), std only = the std half (d = 128). The gap half of every encoder with an earlier `export_npz.py` export is asserted bit-identical to it (24 encoders checked). mean +- sample std over seeds.

### 1. Seeds 0-2

| encoder | readout | seed | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | val mean |
|---|---|---|---|---|---|---|---|---|---|
| Random init | gap | 0 | 0.4824 | 0.6862 | 0.5843 | 0.1446 | 0.6042 | 0.3744 | **0.4793** |
| Random init | gap | 1 | 0.2272 | 0.7275 | 0.4773 | 0.3387 | 0.6176 | 0.4781 | **0.4777** |
| Random init | gap | 2 | 0.2358 | 0.7664 | 0.5011 | 0.1857 | 0.6627 | 0.4242 | **0.4627** |
| **Random init** | **gap** | mean +- std | 0.3151 +- 0.1449 | 0.7267 +- 0.0401 | 0.5209 +- 0.0561 | 0.2230 +- 0.1023 | 0.6282 +- 0.0306 | 0.4256 +- 0.0519 | **0.4732 +- 0.0092** |
| Random init | mean+std | 0 | 0.0276 | 0.2554 | 0.1415 | 0.0421 | 0.2633 | 0.1527 | **0.1471** |
| Random init | mean+std | 1 | 0.0241 | 0.2702 | 0.1471 | 0.0433 | 0.2855 | 0.1644 | **0.1557** |
| Random init | mean+std | 2 | 0.0223 | 0.2827 | 0.1525 | 0.0467 | 0.2787 | 0.1627 | **0.1576** |
| **Random init** | **mean+std** | mean +- std | 0.0246 +- 0.0027 | 0.2694 +- 0.0137 | 0.1470 +- 0.0055 | 0.0440 +- 0.0023 | 0.2758 +- 0.0113 | 0.1599 +- 0.0063 | **0.1535 +- 0.0056** |
| Random init | std only | 0 | 0.0299 | 0.2730 | 0.1515 | 0.0288 | 0.2160 | 0.1224 | **0.1369** |
| Random init | std only | 1 | 0.0254 | 0.2805 | 0.1530 | 0.0249 | 0.2357 | 0.1303 | **0.1416** |
| Random init | std only | 2 | 0.0233 | 0.2869 | 0.1551 | 0.0330 | 0.2359 | 0.1345 | **0.1448** |
| **Random init** | **std only** | mean +- std | 0.0262 +- 0.0034 | 0.2801 +- 0.0070 | 0.1532 +- 0.0018 | 0.0289 +- 0.0041 | 0.2292 +- 0.0115 | 0.1291 +- 0.0061 | **0.1411 +- 0.0039** |
| VICReg ep 8 | gap | 0 | 0.1415 | 0.4254 | 0.2834 | 0.1602 | 0.3587 | 0.2594 | **0.2714** |
| VICReg ep 8 | gap | 1 | 0.1555 | 0.4055 | 0.2805 | 0.1324 | 0.2809 | 0.2067 | **0.2436** |
| VICReg ep 8 | gap | 2 | 0.1954 | 0.4053 | 0.3003 | 0.1929 | 0.3295 | 0.2612 | **0.2808** |
| **VICReg** | **gap** | mean +- std | 0.1641 +- 0.0280 | 0.4120 +- 0.0115 | 0.2881 +- 0.0107 | 0.1618 +- 0.0303 | 0.3230 +- 0.0393 | 0.2424 +- 0.0310 | **0.2653 +- 0.0193** |
| VICReg ep 8 | mean+std | 0 | 0.0961 | 0.3451 | 0.2206 | 0.1057 | 0.2736 | 0.1897 | **0.2051** |
| VICReg ep 8 | mean+std | 1 | 0.1049 | 0.3504 | 0.2277 | 0.0945 | 0.2568 | 0.1757 | **0.2017** |
| VICReg ep 8 | mean+std | 2 | 0.1428 | 0.3031 | 0.2230 | 0.1273 | 0.2679 | 0.1976 | **0.2103** |
| **VICReg** | **mean+std** | mean +- std | 0.1146 +- 0.0248 | 0.3329 +- 0.0259 | 0.2237 +- 0.0036 | 0.1092 +- 0.0167 | 0.2661 +- 0.0086 | 0.1876 +- 0.0111 | **0.2057 +- 0.0043** |
| VICReg ep 8 | std only | 0 | 0.2716 | 0.4214 | 0.3465 | 0.1469 | 0.2840 | 0.2155 | **0.2810** |
| VICReg ep 8 | std only | 1 | 0.2430 | 0.4320 | 0.3375 | 0.1839 | 0.2882 | 0.2360 | **0.2868** |
| VICReg ep 8 | std only | 2 | 0.2774 | 0.3837 | 0.3306 | 0.1625 | 0.3085 | 0.2355 | **0.2830** |
| **VICReg** | **std only** | mean +- std | 0.2640 +- 0.0184 | 0.4124 +- 0.0254 | 0.3382 +- 0.0080 | 0.1644 +- 0.0185 | 0.2936 +- 0.0131 | 0.2290 +- 0.0117 | **0.2836 +- 0.0029** |
| Ours (pooled VC) ep 6 | gap | 0 | 0.1241 | 0.3903 | 0.2572 | 0.0918 | 0.4516 | 0.2717 | **0.2644** |
| Ours (pooled VC) ep 6 | gap | 1 | 0.0889 | 0.3637 | 0.2263 | 0.0794 | 0.4537 | 0.2665 | **0.2464** |
| Ours (pooled VC) ep 6 | gap | 2 | 0.0943 | 0.4326 | 0.2634 | 0.0726 | 0.4996 | 0.2861 | **0.2748** |
| **Ours (pooled VC)** | **gap** | mean +- std | 0.1024 +- 0.0190 | 0.3955 +- 0.0348 | 0.2490 +- 0.0199 | 0.0813 +- 0.0097 | 0.4683 +- 0.0271 | 0.2748 +- 0.0102 | **0.2619 +- 0.0144** |
| Ours (pooled VC) ep 6 | mean+std | 0 | 0.0406 | 0.2840 | 0.1623 | 0.0527 | 0.2434 | 0.1481 | **0.1552** |
| Ours (pooled VC) ep 6 | mean+std | 1 | 0.0394 | 0.2824 | 0.1609 | 0.0411 | 0.2772 | 0.1591 | **0.1600** |
| Ours (pooled VC) ep 6 | mean+std | 2 | 0.0321 | 0.2695 | 0.1508 | 0.0400 | 0.2939 | 0.1670 | **0.1589** |
| **Ours (pooled VC)** | **mean+std** | mean +- std | 0.0374 +- 0.0046 | 0.2786 +- 0.0080 | 0.1580 +- 0.0063 | 0.0446 +- 0.0070 | 0.2715 +- 0.0257 | 0.1580 +- 0.0095 | **0.1580 +- 0.0025** |
| Ours (pooled VC) ep 6 | std only | 0 | 0.0528 | 0.3093 | 0.1810 | 0.0444 | 0.1952 | 0.1198 | **0.1504** |
| Ours (pooled VC) ep 6 | std only | 1 | 0.0464 | 0.3220 | 0.1842 | 0.0393 | 0.2583 | 0.1488 | **0.1665** |
| Ours (pooled VC) ep 6 | std only | 2 | 0.0360 | 0.3098 | 0.1729 | 0.0330 | 0.2249 | 0.1290 | **0.1509** |
| **Ours (pooled VC)** | **std only** | mean +- std | 0.0451 +- 0.0085 | 0.3137 +- 0.0072 | 0.1794 +- 0.0058 | 0.0389 +- 0.0057 | 0.2262 +- 0.0316 | 0.1325 +- 0.0148 | **0.1560 +- 0.0091** |

Random init seeds are three different initializations of the untrained encoder; trained seeds are the three training runs.

### 2. Other methods, seed 0, best epochs

| encoder | readout | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | val mean |
|---|---|---|---|---|---|---|---|---|
| No reg. ep 8 | gap | 0.1198 | 0.5103 | 0.3150 | 0.2228 | 0.3113 | 0.2670 | **0.2910** |
| No reg. ep 8 | mean+std | 0.0749 | 0.3782 | 0.2266 | 0.2198 | 0.2634 | 0.2416 | **0.2341** |
| No reg. ep 8 | std only | 0.1576 | 0.4325 | 0.2950 | 0.2472 | 0.2821 | 0.2646 | **0.2798** |
| SIGReg ep 10 | gap | 0.1412 | 0.3417 | 0.2415 | 0.2748 | 0.4530 | 0.3639 | **0.3027** |
| SIGReg ep 10 | mean+std | 0.0477 | 0.2634 | 0.1555 | 0.0855 | 0.2739 | 0.1797 | **0.1676** |
| SIGReg ep 10 | std only | 0.0605 | 0.3009 | 0.1807 | 0.0637 | 0.2826 | 0.1731 | **0.1769** |
| SVReg ep 15 | gap | 0.1345 | 0.3760 | 0.2553 | 0.5492 | 0.5270 | 0.5381 | **0.3967** |
| SVReg ep 15 | mean+std | 0.0871 | 0.2989 | 0.1930 | 0.2179 | 0.3363 | 0.2771 | **0.2351** |
| SVReg ep 15 | std only | 0.1077 | 0.4306 | 0.2692 | 0.1812 | 0.3405 | 0.2608 | **0.2650** |

### 3. Over training (val mean; linear and kNN in `results/readout_controls/epoch_series.csv`)

| method | epoch | seeds | gap | mean+std | std only |
|---|---|---|---|---|---|
| Ours (pooled VC) | 2 | 1 | 0.3579 | 0.1689 | 0.1524 |
| Ours (pooled VC) | 4 | 1 | 0.2697 | 0.1551 | 0.1484 |
| Ours (pooled VC) | 6 | 3 | 0.2619 +- 0.0144 | 0.1580 +- 0.0025 | 0.1560 +- 0.0091 |
| Ours (pooled VC) | 8 | 1 | 0.3031 | 0.1676 | 0.1622 |
| Ours (pooled VC) | 10 | 1 | 0.3549 | 0.1774 | 0.1810 |
| Ours (pooled VC) | 12 | 1 | 0.3593 | 0.1875 | 0.1905 |
| Ours (pooled VC) | 14 | 1 | 0.3589 | 0.1922 | 0.1997 |
| Ours (pooled VC) | 15 | 1 | 0.3565 | 0.1922 | 0.2004 |
| VICReg | 2 | 1 | 0.3447 | 0.1379 | 0.1288 |
| VICReg | 4 | 1 | 0.3716 | 0.1498 | 0.1601 |
| VICReg | 6 | 1 | 0.2762 | 0.1730 | 0.1929 |
| VICReg | 8 | 3 | 0.2653 +- 0.0193 | 0.2057 +- 0.0043 | 0.2836 +- 0.0029 |
| VICReg | 10 | 1 | 0.2827 | 0.2235 | 0.3144 |
| VICReg | 12 | 1 | 0.2839 | 0.2232 | 0.3245 |
| VICReg | 14 | 1 | 0.2853 | 0.2252 | 0.3280 |
| VICReg | 15 | 1 | 0.2850 | 0.2258 | 0.3291 |

Figure: `results/figures_v3/readout_vs_epoch.png` (random-init values, mean over its three initializations, as gray lines).

### 4. No encoder: statistics of the input tensor

Per (field channel, frame) spatial mean and std of the encoder input (after our normalization), 11 x 4 = 44 pairs: gap = the 44 means, std only = the 44 stds, mean+std = 88-d.

| features | readout | d | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | val mean |
|---|---|---|---|---|---|---|---|---|---|
| Input statistics (no encoder) | gap | 44 | 0.7596 | 0.8208 | 0.7902 | 0.4476 | 0.3308 | 0.3892 | **0.5897** |
| Input statistics (no encoder) | mean+std | 88 | 0.0132 | 0.3006 | 0.1569 | 0.0402 | 0.2937 | 0.1670 | **0.1619** |
| Input statistics (no encoder) | std only | 44 | 0.0135 | 0.2978 | 0.1556 | 0.0157 | 0.1741 | 0.0949 | **0.1253** |

### 5. Train out-of-fold (5-fold GroupKFold by trajectory, settings chosen on val)

| encoder | readout | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | OOF mean | val mean |
|---|---|---|---|---|---|---|---|---|---|
| Random init | gap | 0.5695 | 0.8301 | 0.6998 | 0.1989 | 0.6710 | 0.4350 | **0.5674** | 0.4793 |
| Random init | mean+std | 0.0448 | 0.2967 | 0.1708 | 0.0884 | 0.3878 | 0.2381 | **0.2044** | 0.1471 |
| VICReg ep 8 | gap | 0.1607 | 0.5157 | 0.3382 | 0.2123 | 0.4695 | 0.3409 | **0.3396** | 0.2714 |
| VICReg ep 8 | mean+std | 0.1187 | 0.4367 | 0.2777 | 0.1910 | 0.3545 | 0.2728 | **0.2752** | 0.2051 |
| Ours ep 6 | gap | 0.1521 | 0.5086 | 0.3303 | 0.1391 | 0.5639 | 0.3515 | **0.3409** | 0.2644 |
| Ours ep 6 | mean+std | 0.0567 | 0.3478 | 0.2023 | 0.1023 | 0.3798 | 0.2411 | **0.2217** | 0.1552 |
| Input statistics | gap | 0.9862 | 0.9836 | 0.9849 | 0.7627 | 0.4420 | 0.6024 | **0.7936** | 0.5897 |
| Input statistics | mean+std | 0.0289 | 0.3920 | 0.2104 | 0.0634 | 0.3849 | 0.2242 | **0.2173** | 0.1619 |

### 6. Variance tree of each readout (train, standardized)

| encoder | readout | d | combo | traj | window |
|---|---|---|---|---|---|
| Random init | gap | 128 | 0.110 | 0.111 | 0.779 |
| Random init | mean+std | 256 | 0.245 | 0.098 | 0.657 |
| Random init | std only | 128 | 0.379 | 0.085 | 0.536 |
| VICReg ep 8 | gap | 128 | 0.125 | 0.087 | 0.789 |
| VICReg ep 8 | mean+std | 256 | 0.140 | 0.082 | 0.778 |
| VICReg ep 8 | std only | 128 | 0.156 | 0.076 | 0.768 |
| Ours ep 6 | gap | 128 | 0.168 | 0.057 | 0.775 |
| Ours ep 6 | mean+std | 256 | 0.258 | 0.067 | 0.675 |
| Ours ep 6 | std only | 128 | 0.348 | 0.077 | 0.574 |
| Input statistics | gap | 44 | 0.016 | 0.058 | 0.926 |
| Input statistics | mean+std | 88 | 0.277 | 0.049 | 0.675 |
| Input statistics | std only | 44 | 0.538 | 0.039 | 0.423 |
