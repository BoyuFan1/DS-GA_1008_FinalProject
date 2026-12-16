# Error anatomy of the val probes (A2 of docs/report_analysis_spec.md)

Written by `scripts/error_anatomy.py`. Val only for the official-protocol numbers; never test. MSE on labels z-scored with the train statistics, as `score.py` (so 1.0 = predicting the train mean). The probes are score.py's (settings chosen on val) and their aggregate val MSE matches score.py's `probe.json` to 1e-4 (asserted). Seed 0.

## 1. Per target and probe

| run | probe | setting | val alpha | val zeta | val mean | val, trajectory-mean prediction: alpha / zeta / mean | train out-of-fold: alpha / zeta / mean |
|---|---|---|---|---|---|---|---|
| Random init | linear | 10 | 0.4824 | 0.6862 | 0.5843 | 0.3173 / 0.5799 / 0.4486 | 0.5695 / 0.8301 / 0.6998 |
| Random init | knn | 20 | 0.1446 | 0.6042 | 0.3744 | 0.0493 / 0.4694 / 0.2594 | 0.1989 / 0.6710 / 0.4350 |
| VICReg ep 8 | linear | 10 | 0.1415 | 0.4254 | 0.2834 | 0.0297 / 0.2905 / 0.1601 | 0.1607 / 0.5157 / 0.3382 |
| VICReg ep 8 | knn | 20 | 0.1602 | 0.3587 | 0.2594 | 0.0574 / 0.2312 / 0.1443 | 0.2123 / 0.4695 / 0.3409 |
| Ours (pooled VC) ep 6 | linear | 10 | 0.1241 | 0.3903 | 0.2572 | 0.0219 / 0.2434 / 0.1326 | 0.1521 / 0.5086 / 0.3303 |
| Ours (pooled VC) ep 6 | knn | 10 | 0.0918 | 0.4516 | 0.2717 | 0.0201 / 0.2795 / 0.1498 | 0.1391 / 0.5639 / 0.3515 |

Trajectory-mean prediction: the 74 window predictions of each of the 24 val trajectories averaged, scored once per trajectory (analysis only).

## 2. Per (alpha, zeta) combination (mean of the two targets' MSE)

Val covers 16 of the 45 combinations; train out-of-fold covers all 45 (5-fold GroupKFold by trajectory, the val-chosen settings). Grids: `results/error_anatomy/grid_*.csv`, figure `results/figures_v3/error_map.png` (zeta MSE).

| run | probe | split | 3 worst cells (alpha, zeta) MSE | 3 best cells |
|---|---|---|---|---|
| Random init | linear | val | (-4, 1) 1.366, (-1, 15) 1.318, (-4, 17) 1.229 | (-2, 11) 0.147, (-3, 7) 0.167, (-4, 11) 0.215 |
| Random init | linear | train OOF | (-1, 17) 1.750, (-1, 1) 1.517, (-5, 1) 1.491 | (-3, 9) 0.120, (-2, 11) 0.156, (-3, 11) 0.176 |
| Random init | knn | val | (-4, 17) 0.831, (-4, 1) 0.819, (-5, 15) 0.781 | (-2, 11) 0.105, (-3, 13) 0.122, (-4, 11) 0.163 |
| Random init | knn | train OOF | (-5, 17) 1.058, (-5, 1) 0.977, (-4, 17) 0.831 | (-4, 11) 0.096, (-2, 11) 0.109, (-4, 9) 0.112 |
| VICReg ep 8 | linear | val | (-1, 15) 0.966, (-4, 17) 0.522, (-2, 7) 0.485 | (-2, 13) 0.078, (-1, 9) 0.111, (-4, 11) 0.118 |
| VICReg ep 8 | linear | train OOF | (-1, 17) 1.543, (-1, 15) 0.762, (-1, 3) 0.651 | (-3, 9) 0.104, (-3, 11) 0.104, (-4, 11) 0.108 |
| VICReg ep 8 | knn | val | (-2, 3) 0.640, (-3, 1) 0.522, (-4, 1) 0.496 | (-3, 13) 0.064, (-1, 9) 0.084, (-2, 13) 0.087 |
| VICReg ep 8 | knn | train OOF | (-1, 17) 0.822, (-5, 1) 0.716, (-2, 17) 0.619 | (-3, 13) 0.091, (-3, 11) 0.101, (-2, 11) 0.104 |
| Ours (pooled VC) ep 6 | linear | val | (-4, 17) 0.550, (-1, 15) 0.541, (-1, 5) 0.431 | (-1, 9) 0.086, (-2, 13) 0.108, (-2, 11) 0.116 |
| Ours (pooled VC) ep 6 | linear | train OOF | (-1, 17) 1.201, (-1, 15) 0.697, (-5, 1) 0.669 | (-3, 9) 0.130, (-2, 9) 0.130, (-3, 7) 0.146 |
| Ours (pooled VC) ep 6 | knn | val | (-5, 15) 0.775, (-4, 17) 0.608, (-4, 15) 0.543 | (-4, 5) 0.097, (-1, 9) 0.103, (-3, 13) 0.115 |
| Ours (pooled VC) ep 6 | knn | train OOF | (-5, 17) 1.081, (-2, 17) 0.825, (-1, 17) 0.745 | (-2, 11) 0.138, (-3, 11) 0.139, (-3, 7) 0.140 |

## 3. Against the window's start index t0 (val)

Mean val MSE (both targets) over t0 in the first / middle / last third of 0..73 (`results/error_anatomy/val_by_t0.csv`, figure `results/figures_v3/error_vs_time.png`).

| run | linear | kNN |
|---|---|---|
| Random init | 0.613 / 0.594 / 0.543 | 0.316 / 0.403 / 0.405 |
| VICReg ep 8 | 0.310 / 0.255 / 0.285 | 0.211 / 0.242 / 0.328 |
| Ours (pooled VC) ep 6 | 0.321 / 0.234 / 0.215 | 0.244 / 0.262 / 0.311 |

## Reading

Zeta carries most of the error: for the trained encoders its val MSE is 2.2-4.9 times alpha's (VICReg ep 8 linear
0.425 vs 0.142, Ours ep 6 kNN 0.452 vs 0.092; Random init linear only 1.4 times). By combination, the error sits at the edges of the parameter grid,
above all high zeta: on train out-of-fold, all 12 of the three worst cells per method and probe lie on the edge of the
grid (alpha = -5 or -1, or zeta = 1 or 17), (-1, 17) is among them for all four, and all 12 best cells are interior
(alpha -4 to -2, zeta 7-13), so the probes pull extreme labels toward the middle.
Over time, the linear error is highest for the first three windows of a trajectory (about 0.7 at t0 = 0, the initial
transient) and flat afterwards, while the kNN error grows with t0 (VICReg 0.211 / 0.242 / 0.328 over the thirds of
0..73). Averaging the 74 window predictions of a trajectory roughly halves the MSE (VICReg linear 0.283 -> 0.160,
Ours linear 0.257 -> 0.133), so much of the error is window-to-window scatter inside a trajectory rather than a bias
shared by the whole trajectory, in line with the 78% within-trajectory share of A1. Train out-of-fold MSE (0.33-0.35)
is above val (0.26-0.28) partly because val holds fewer edge combinations (7 of 16, against 24 of 45 overall): on train
out-of-fold the 16 val combinations average 0.29-0.31 and the other 29 average 0.33-0.36.
