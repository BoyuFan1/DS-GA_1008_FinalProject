# Readouts on test (pre-registered; post hoc, after the Dec 12 submission)

Written by `scripts/readout_test.py`. Pre-registration: `results/readout_test_prereg.md`, committed before any
test feature was computed. 13 feature sets x 3 readouts = 39 files, each scored **once** with the unmodified
`python score.py --test` (sha256 prefix in the receipts); every score is reported below and nothing was changed
after scoring. Model selection is unchanged: epochs frozen on val, probe settings chosen on val by score.py.
The submission (`embeddings/3_People.npz`, Ours ep 6 seed 0, mean readout) is unchanged; these numbers are
not a resubmission.

MSE on test, z-scored targets. mean = (linear + kNN) / 2, computed here from the two printed values.
Readouts of the per-channel spatial statistics (`scripts/export_stats.py`, eval mode, fp32, no input noise):
mean = global average pooling (the submission's readout), std = per-channel population std over positions,
mean+std = both. Encoders: d = 128 per half; input statistics: 11 fields x 4 frames = 44 per half.

Sanity check (passed before the other 34 scores): the mean readout of the five seed-0 encoders reproduces
`results/test_table.md` (linear and kNN, both targets) to 0.0001. These five files are byte-identical
to the Dec 12 test files (same sha256 prefix in the receipts; the Ours one is `3_People.npz`, `f430e55d8ea9`),
so their scores are the Dec 12 scores, not new information.

## Every score

| feature set | seed | readout | d | linear α | linear ζ | **linear** | kNN α | kNN ζ | **kNN** | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Input statistics (no encoder) | - | mean | 44 | 0.7186 | 0.9385 | **0.8286** | 0.6074 | 0.3059 | **0.4566** | 0.6426 |
| Input statistics (no encoder) | - | std | 44 | 0.0382 | 0.3298 | **0.1840** | 0.0630 | 0.1826 | **0.1228** | 0.1534 |
| Input statistics (no encoder) | - | mean+std | 88 | 0.0374 | 0.3278 | **0.1826** | 0.0837 | 0.2509 | **0.1673** | 0.1749 |
| Random init | 0 | mean | 128 | 0.4032 | 0.7146 | **0.5589** | 0.1755 | 0.6829 | **0.4292** | 0.4940 |
| Random init | 0 | std | 128 | 0.0486 | 0.2034 | **0.1260** | 0.0562 | 0.2463 | **0.1512** | 0.1386 |
| Random init | 0 | mean+std | 256 | 0.0466 | 0.1901 | **0.1183** | 0.0687 | 0.2869 | **0.1778** | 0.1481 |
| Random init | 1 | mean | 128 | 0.2516 | 0.7162 | **0.4839** | 0.3585 | 0.6863 | **0.5224** | 0.5031 |
| Random init | 1 | std | 128 | 0.0469 | 0.2311 | **0.1390** | 0.0486 | 0.2575 | **0.1531** | 0.1461 |
| Random init | 1 | mean+std | 256 | 0.0442 | 0.2186 | **0.1314** | 0.0665 | 0.3578 | **0.2121** | 0.1718 |
| Random init | 2 | mean | 128 | 0.2552 | 0.7496 | **0.5024** | 0.2222 | 0.6554 | **0.4388** | 0.4706 |
| Random init | 2 | std | 128 | 0.0521 | 0.2490 | **0.1506** | 0.0611 | 0.2271 | **0.1441** | 0.1474 |
| Random init | 2 | mean+std | 256 | 0.0487 | 0.2492 | **0.1490** | 0.0737 | 0.2655 | **0.1696** | 0.1593 |
| VICReg ep 8 | 0 | mean | 128 | 0.1499 | 0.4538 | **0.3018** | 0.1836 | 0.4405 | **0.3121** | 0.3070 |
| VICReg ep 8 | 0 | std | 128 | 0.3131 | 0.4265 | **0.3698** | 0.2388 | 0.2753 | **0.2570** | 0.3134 |
| VICReg ep 8 | 0 | mean+std | 256 | 0.1216 | 0.3992 | **0.2604** | 0.1703 | 0.3349 | **0.2526** | 0.2565 |
| VICReg ep 8 | 1 | mean | 128 | 0.1675 | 0.4141 | **0.2908** | 0.1666 | 0.3763 | **0.2714** | 0.2811 |
| VICReg ep 8 | 1 | std | 128 | 0.2535 | 0.4990 | **0.3763** | 0.2407 | 0.3124 | **0.2765** | 0.3264 |
| VICReg ep 8 | 1 | mean+std | 256 | 0.1250 | 0.4120 | **0.2685** | 0.1475 | 0.3187 | **0.2331** | 0.2508 |
| VICReg ep 8 | 2 | mean | 128 | 0.2514 | 0.4116 | **0.3315** | 0.1898 | 0.3801 | **0.2850** | 0.3083 |
| VICReg ep 8 | 2 | std | 128 | 0.2840 | 0.4956 | **0.3898** | 0.2312 | 0.3003 | **0.2658** | 0.3278 |
| VICReg ep 8 | 2 | mean+std | 256 | 0.1636 | 0.3834 | **0.2735** | 0.1688 | 0.2884 | **0.2286** | 0.2510 |
| Ours (pooled VC) ep 6 | 0 | mean | 128 | 0.1113 | 0.4552 | **0.2833** | 0.1372 | 0.5484 | **0.3428** | 0.3130 |
| Ours (pooled VC) ep 6 | 0 | std | 128 | 0.0736 | 0.2859 | **0.1798** | 0.0714 | 0.2346 | **0.1530** | 0.1664 |
| Ours (pooled VC) ep 6 | 0 | mean+std | 256 | 0.0609 | 0.2673 | **0.1641** | 0.0804 | 0.2833 | **0.1818** | 0.1729 |
| Ours (pooled VC) ep 6 | 1 | mean | 128 | 0.0818 | 0.4062 | **0.2440** | 0.1015 | 0.4874 | **0.2944** | 0.2692 |
| Ours (pooled VC) ep 6 | 1 | std | 128 | 0.0669 | 0.2881 | **0.1775** | 0.0618 | 0.2491 | **0.1555** | 0.1665 |
| Ours (pooled VC) ep 6 | 1 | mean+std | 256 | 0.0612 | 0.2448 | **0.1530** | 0.0682 | 0.3277 | **0.1980** | 0.1755 |
| Ours (pooled VC) ep 6 | 2 | mean | 128 | 0.0893 | 0.5121 | **0.3007** | 0.0889 | 0.5684 | **0.3286** | 0.3146 |
| Ours (pooled VC) ep 6 | 2 | std | 128 | 0.0584 | 0.3382 | **0.1983** | 0.0554 | 0.2557 | **0.1555** | 0.1769 |
| Ours (pooled VC) ep 6 | 2 | mean+std | 256 | 0.0522 | 0.2831 | **0.1677** | 0.0629 | 0.2930 | **0.1779** | 0.1728 |
| No reg. ep 8 | 0 | mean | 128 | 0.1555 | 0.4149 | **0.2852** | 0.3164 | 0.3269 | **0.3217** | 0.3034 |
| No reg. ep 8 | 0 | std | 128 | 0.1870 | 0.4031 | **0.2951** | 0.3502 | 0.3141 | **0.3321** | 0.3136 |
| No reg. ep 8 | 0 | mean+std | 256 | 0.1175 | 0.3382 | **0.2278** | 0.3144 | 0.2728 | **0.2936** | 0.2607 |
| SIGReg ep 10 | 0 | mean | 128 | 0.1706 | 0.4229 | **0.2967** | 0.3336 | 0.4545 | **0.3941** | 0.3454 |
| SIGReg ep 10 | 0 | std | 128 | 0.0723 | 0.3278 | **0.2001** | 0.0973 | 0.2756 | **0.1864** | 0.1933 |
| SIGReg ep 10 | 0 | mean+std | 256 | 0.0615 | 0.3000 | **0.1807** | 0.1099 | 0.3148 | **0.2124** | 0.1966 |
| SVReg ep 15 | 0 | mean | 128 | 0.1316 | 0.3576 | **0.2446** | 0.5613 | 0.5532 | **0.5572** | 0.4009 |
| SVReg ep 15 | 0 | std | 128 | 0.1037 | 0.5017 | **0.3027** | 0.2377 | 0.4682 | **0.3530** | 0.3278 |
| SVReg ep 15 | 0 | mean+std | 256 | 0.0924 | 0.3470 | **0.2197** | 0.2990 | 0.3878 | **0.3434** | 0.2815 |

## Summary (mean ± sample std over seeds 0-2 where there are 3 seeds)

| feature set | n | readout | linear | kNN | mean |
|---|---|---|---|---|---|
| Input statistics (no encoder) | 1 | mean | 0.8286 | 0.4566 | 0.6426 |
| Input statistics (no encoder) | 1 | std | 0.1840 | 0.1228 | 0.1534 |
| Input statistics (no encoder) | 1 | mean+std | 0.1826 | 0.1673 | 0.1749 |
| Random init | 3 | mean | 0.5151 ± 0.0391 | 0.4635 ± 0.0513 | 0.4893 ± 0.0168 |
| Random init | 3 | std | 0.1385 ± 0.0123 | 0.1495 ± 0.0047 | 0.1440 ± 0.0047 |
| Random init | 3 | mean+std | 0.1329 ± 0.0154 | 0.1865 ± 0.0225 | 0.1597 ± 0.0119 |
| VICReg ep 8 | 3 | mean | 0.3080 ± 0.0211 | 0.2895 ± 0.0207 | 0.2988 ± 0.0153 |
| VICReg ep 8 | 3 | std | 0.3786 ± 0.0102 | 0.2664 ± 0.0098 | 0.3225 ± 0.0079 |
| VICReg ep 8 | 3 | mean+std | 0.2675 ± 0.0066 | 0.2381 ± 0.0128 | 0.2528 ± 0.0032 |
| Ours (pooled VC) ep 6 | 3 | mean | 0.2760 ± 0.0290 | 0.3219 ± 0.0249 | 0.2990 ± 0.0258 |
| Ours (pooled VC) ep 6 | 3 | std | 0.1852 ± 0.0114 | 0.1547 ± 0.0014 | 0.1699 ± 0.0060 |
| Ours (pooled VC) ep 6 | 3 | mean+std | 0.1616 ± 0.0077 | 0.1859 ± 0.0107 | 0.1737 ± 0.0015 |
| No reg. ep 8 | 1 | mean | 0.2852 | 0.3217 | 0.3034 |
| No reg. ep 8 | 1 | std | 0.2951 | 0.3321 | 0.3136 |
| No reg. ep 8 | 1 | mean+std | 0.2278 | 0.2936 | 0.2607 |
| SIGReg ep 10 | 1 | mean | 0.2967 | 0.3941 | 0.3454 |
| SIGReg ep 10 | 1 | std | 0.2001 | 0.1864 | 0.1933 |
| SIGReg ep 10 | 1 | mean+std | 0.1807 | 0.2124 | 0.1966 |
| SVReg ep 15 | 1 | mean | 0.2446 | 0.5572 | 0.4009 |
| SVReg ep 15 | 1 | std | 0.3027 | 0.3530 | 0.3278 |
| SVReg ep 15 | 1 | mean+std | 0.2197 | 0.3434 | 0.2815 |

## Provenance

Statistics: `python scripts/export_stats.py --data-config configs/vicreg.yaml --out-dir embeddings/stats_test --splits train val test --encoder input=input --encoder random_init-seed0=random:0 --encoder random_init-seed1=random:1 --encoder random_init-seed2=random:2 --encoder 'vicreg-ep8-seed0=<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-vicreg-seed0/ConvEncoder_7.pth' --encoder 'vicreg-ep8-seed1=<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-vicreg-seed1/ConvEncoder_7.pth' --encoder 'vicreg-ep8-seed2=<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-vicreg-seed2/ConvEncoder_7.pth' --encoder 'pooledvc-s4-ep6-seed0=<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-pooledvc-s4-seed0/ConvEncoder_5.pth' --encoder 'pooledvc-s4-ep6-seed1=<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-pooledvc-s4-seed1/ConvEncoder_5.pth' --encoder 'pooledvc-s4-ep6-seed2=<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-pooledvc-s4-seed2/ConvEncoder_5.pth' --encoder 'noreg-ep8-seed0=<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-noreg-seed0/ConvEncoder_7.pth' --encoder 'sigreg-ep10-seed0=<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-sigreg-seed0/ConvEncoder_9.pth' --encoder 'svreg-ep15-seed0=<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-svreg-seed0/last.pt'`

Readout files: `embeddings/readout_test/<feature set>_<mean|std|mean_std>.npz` (not committed). Raw score.py
output, with the exact command lines: `results/readout_test/score_sanity.txt` (the five seed-0 mean
files) and `results/readout_test/score_rest.txt` (the other 34).

## Receipt lines

```text
receipt input_mean.npz  file 0fb3ccd7a1c3  score.py dfd130feadab  F 4  d 44  linear 0.8286  kNN 0.4566
receipt input_std.npz  file 73d0342105ea  score.py dfd130feadab  F 4  d 44  linear 0.1840  kNN 0.1228
receipt input_mean_std.npz  file 1569b7480e3a  score.py dfd130feadab  F 4  d 88  linear 0.1826  kNN 0.1673
receipt random_init-seed0_mean.npz  file c019d38a2d76  score.py dfd130feadab  F 4  d 128  linear 0.5589  kNN 0.4292
receipt random_init-seed0_std.npz  file 797d02ec288a  score.py dfd130feadab  F 4  d 128  linear 0.1260  kNN 0.1512
receipt random_init-seed0_mean_std.npz  file a219867341c1  score.py dfd130feadab  F 4  d 256  linear 0.1183  kNN 0.1778
receipt random_init-seed1_mean.npz  file 3a2e69d79516  score.py dfd130feadab  F 4  d 128  linear 0.4839  kNN 0.5224
receipt random_init-seed1_std.npz  file a67f7de4b581  score.py dfd130feadab  F 4  d 128  linear 0.1390  kNN 0.1531
receipt random_init-seed1_mean_std.npz  file 2e72479c4df8  score.py dfd130feadab  F 4  d 256  linear 0.1314  kNN 0.2121
receipt random_init-seed2_mean.npz  file d4fd5898a997  score.py dfd130feadab  F 4  d 128  linear 0.5024  kNN 0.4388
receipt random_init-seed2_std.npz  file 1fed463dafd2  score.py dfd130feadab  F 4  d 128  linear 0.1506  kNN 0.1441
receipt random_init-seed2_mean_std.npz  file 88989543e8f3  score.py dfd130feadab  F 4  d 256  linear 0.1490  kNN 0.1696
receipt vicreg-ep8-seed0_mean.npz  file 1655742d29d9  score.py dfd130feadab  F 4  d 128  linear 0.3018  kNN 0.3121
receipt vicreg-ep8-seed0_std.npz  file e22b466cfa1e  score.py dfd130feadab  F 4  d 128  linear 0.3698  kNN 0.2570
receipt vicreg-ep8-seed0_mean_std.npz  file 0b10e28f83ab  score.py dfd130feadab  F 4  d 256  linear 0.2604  kNN 0.2526
receipt vicreg-ep8-seed1_mean.npz  file 3b31b1ffd4a8  score.py dfd130feadab  F 4  d 128  linear 0.2908  kNN 0.2714
receipt vicreg-ep8-seed1_std.npz  file 8b133c107aa5  score.py dfd130feadab  F 4  d 128  linear 0.3763  kNN 0.2765
receipt vicreg-ep8-seed1_mean_std.npz  file 10e05e3215f0  score.py dfd130feadab  F 4  d 256  linear 0.2685  kNN 0.2331
receipt vicreg-ep8-seed2_mean.npz  file e58573630a9f  score.py dfd130feadab  F 4  d 128  linear 0.3315  kNN 0.2850
receipt vicreg-ep8-seed2_std.npz  file 44014aa71da4  score.py dfd130feadab  F 4  d 128  linear 0.3898  kNN 0.2658
receipt vicreg-ep8-seed2_mean_std.npz  file f233f6ce206d  score.py dfd130feadab  F 4  d 256  linear 0.2735  kNN 0.2286
receipt pooledvc-s4-ep6-seed0_mean.npz  file f430e55d8ea9  score.py dfd130feadab  F 4  d 128  linear 0.2833  kNN 0.3428
receipt pooledvc-s4-ep6-seed0_std.npz  file ee0f6d4ef3d0  score.py dfd130feadab  F 4  d 128  linear 0.1798  kNN 0.1530
receipt pooledvc-s4-ep6-seed0_mean_std.npz  file 65677e4c3402  score.py dfd130feadab  F 4  d 256  linear 0.1641  kNN 0.1818
receipt pooledvc-s4-ep6-seed1_mean.npz  file c7b1c05d26a6  score.py dfd130feadab  F 4  d 128  linear 0.2440  kNN 0.2944
receipt pooledvc-s4-ep6-seed1_std.npz  file ac5a7179a2cd  score.py dfd130feadab  F 4  d 128  linear 0.1775  kNN 0.1555
receipt pooledvc-s4-ep6-seed1_mean_std.npz  file a00ab42d439e  score.py dfd130feadab  F 4  d 256  linear 0.1530  kNN 0.1980
receipt pooledvc-s4-ep6-seed2_mean.npz  file 3869f79ef9c2  score.py dfd130feadab  F 4  d 128  linear 0.3007  kNN 0.3286
receipt pooledvc-s4-ep6-seed2_std.npz  file 85237ef01508  score.py dfd130feadab  F 4  d 128  linear 0.1983  kNN 0.1555
receipt pooledvc-s4-ep6-seed2_mean_std.npz  file b93e19a350a2  score.py dfd130feadab  F 4  d 256  linear 0.1677  kNN 0.1779
receipt noreg-ep8-seed0_mean.npz  file 5fefdc09c53a  score.py dfd130feadab  F 4  d 128  linear 0.2852  kNN 0.3217
receipt noreg-ep8-seed0_std.npz  file 3a12bf241c29  score.py dfd130feadab  F 4  d 128  linear 0.2951  kNN 0.3321
receipt noreg-ep8-seed0_mean_std.npz  file c8c3fb7652b0  score.py dfd130feadab  F 4  d 256  linear 0.2278  kNN 0.2936
receipt sigreg-ep10-seed0_mean.npz  file d720fe9e0371  score.py dfd130feadab  F 4  d 128  linear 0.2967  kNN 0.3941
receipt sigreg-ep10-seed0_std.npz  file 42d6a09a5461  score.py dfd130feadab  F 4  d 128  linear 0.2001  kNN 0.1864
receipt sigreg-ep10-seed0_mean_std.npz  file 75f33ff17822  score.py dfd130feadab  F 4  d 256  linear 0.1807  kNN 0.2124
receipt svreg-ep15-seed0_mean.npz  file 8601b2278aec  score.py dfd130feadab  F 4  d 128  linear 0.2446  kNN 0.5572
receipt svreg-ep15-seed0_std.npz  file 8f75d086846b  score.py dfd130feadab  F 4  d 128  linear 0.3027  kNN 0.3530
receipt svreg-ep15-seed0_mean_std.npz  file 8620899cc322  score.py dfd130feadab  F 4  d 256  linear 0.2197  kNN 0.3434
```
