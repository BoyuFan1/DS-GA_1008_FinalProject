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
