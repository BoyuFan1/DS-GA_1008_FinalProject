# Report sources: where every number in the abstract and Sections 1, 4, 5, 6, 7 comes from

Collected on Dec 17, 2026 from the working comments of the Overleaf source before they were removed.
All paths are relative to the repository root on branch `criterion-v0`. Numbers in the report are rounded
from the values listed here. Sections 2, 3, 8 and the tables keep their own source comments in the LaTeX files.

## Abstract and Section 1 (Introduction)

- Baselines: `results/seeds_summary.md` (No reg. pooled std about 1e-4, SIGReg pooled RankMe about 2, SVReg about 8 of 128).
- Between-window share of VICReg, seeds 0-2: 0.0052 / 0.0058 / 0.0054 (`results/between_share_seeds.md`).
- Three seeds, validation (`results/seeds_summary.md`): Ours 0.2619, VICReg 0.2652.
- Three seeds, test (`results/readout_test.md`): Ours 0.2990, VICReg 0.2988; Ours std readout 0.1699 ("from 0.30 to 0.17").
- Input statistics, std: 0.1253 validation (`results/readout_ablation.md`, A3b part 4), 0.1534 test (`results/readout_test.md`); best trained encoder 0.1560 and 0.1699.
- JEPA definition: Assran et al. 2023 (arXiv 2301.08243), title and authors checked on the paper's first page.

## Section 4 (Baselines and the diagnosis)

- Scores are three-seed means from `results/seeds_summary.md` (commit 2f5b481).
- No reg.: `results/noreg-ep8/seed0/collapse.json` pooled.std_median 0.000138; pooled std median over seeds 1.4e-4 / 1.2e-4 / 4.9e-5 (`results/between_share_seeds.md`); validation mean 0.3601 +- 0.0609 (per seed 0.2910 / 0.4059 / 0.3834); pooled RankMe 29.2 / 23.5 / 43.2; VICReg mean 0.2652.
- SIGReg, SVReg: pooled RankMe 2.1 / 1.8 / 1.9 and 8.2 / 8.9 / 8.5; linear 0.2891 and 0.2748 vs VICReg 0.2881; kNN 0.4313 and 0.5066 vs VICReg 0.2424 (`results/seeds_summary.md`). "which we read as" marks an interpretation that was not tested directly.
- Baseline validation means: VICReg 0.2652, No reg. 0.3601, SIGReg 0.3602, SVReg 0.3907.
- Between-window share: VICReg 0.0052 / 0.0058 / 0.0054 (`results/between_share_seeds.md`); seed 0 VICReg 0.0052, Random init 0.0180 (`results/report_tables.md`, Table 1); VICReg over training 0.0257 (epoch 2) to 0.0041 (epoch 15) (`results/epoch_curve.md`).
- Figure 1: `results/*/seed0/dim_std_{pooled,tokens}.csv`, `scripts/variance_split.py`.

## Section 5 (Method)

- Formula checked against `physics_jepa/criteria.py:pooled_vc_terms` (biased variance with eps 1e-4, covariance divided by N - 1, squared off-diagonal sum divided by d) and `configs/pooledvc-s4.yaml` (coeff 45, gamma 1, queue_size 0).
- beta = 45: `results/calibration/summary.json` token_std_grad 13.71, pooled_var_grad 0.308 (ratio 44.6); rule in `docs/criterion_v0_spec.md`, "Calibration".
- Queue: `physics_jepa/criteria.py`, `PooledQueue` and `PooledVC`: first-in, first-out queue of detached pooled vectors (queue_size 2048); statistics on the current 2B = 16 rows plus the stored rows (N up to 2064); only the current rows carry gradient.
- Variants = rows of `results/report_tables.md` Table 3: add + queue (s1), replace (s2), variance only (s3), no queue = final method (s4), correlation (s5), covariance x25 (s6), coefficient 13.5 (s7). `cov_mode "corr"` divides the centered columns by their detached std.
- VICRegL (arXiv 2210.01571, NeurIPS 2022) checked on the paper's first page: VICReg criterion on pooled global vectors and on local feature vectors.

## Section 6.1 (Main result)

- Between-window shares over seeds 0-2 (`results/between_share_seeds.md`): VICReg 0.0054 +- 0.0003, Ours 0.1010 +- 0.0083 (0.0915 / 0.1061 / 0.1056), No reg. 0.0046 +- 0.0034 (0.0074 / 0.0056 / 0.0008).
- Validation, fixed epochs (`results/seeds_summary.md`): Ours mean 0.2619 +- 0.0144, linear 0.2490, kNN 0.2748; VICReg mean 0.2652 +- 0.0193, linear 0.2881, kNN 0.2424. Per seed, linear Ours / VICReg 0.2572/0.2834, 0.2263/0.2805, 0.2634/0.3003; kNN 0.2717/0.2594, 0.2665/0.2067, 0.2861/0.2612. Every Ours and VICReg seed (0.2436 to 0.2807) is below every seed of the other baselines (0.2910 to 0.4597).
- Test, seed 0 (`results/test_table.md`): Ours 0.31305, VICReg 0.30695, No reg. 0.30345, SIGReg 0.34540, SVReg 0.40090; linear Ours 0.2833 vs VICReg 0.3018, kNN 0.3428 vs 0.3121. Validation to test on seed 0: Ours +0.049, VICReg +0.036.
- Test, three seeds (`results/readout_test.md`; list pre-registered in `results/readout_test_prereg.md`, commit a9723e8 before results 8114caf): Ours mean 0.2990 +- 0.0258 (linear 0.2760, kNN 0.3219), VICReg 0.2988 +- 0.0153 (linear 0.3080, kNN 0.2895); in all three seeds Ours has the lower linear error and VICReg the lower kNN error.

## Section 6.2 (Ablations)

- `results/report_tables.md` Table 3 (6 epochs, seed 0): s1 queue 0.3266 (RankMe 22.9), s2 replace 0.4692, s3 variance only 0.4494 (RankMe 3.0), s4 no queue 0.2644 (RankMe 56.9), s5 correlation 0.5176 (RankMe 98.0), s6 covariance x25 0.4240, s7 coefficient 13.5 0.3663, VICReg epoch 6 0.2762.

## Section 6.3 (Training dynamics and variance)

- `results/variance_tree.md` epoch series: the only (seed, epoch) where VICReg's linear error is lower is seed 0, epoch 2. kNN mean over seeds: Ours 0.2748 (epoch 6) to 0.3469 (epoch 15), VICReg 0.2633 to 0.2409. Seed 0 validation mean of Ours: 0.2644 (epoch 6), 0.3565 (epoch 15).
- Prediction: `results/variance_tree.md`, "Prediction (written before any number below was computed)"; commit 07a085b precedes the analysis commit c9c0d1d. Data levels: 45 combinations, 175 training trajectories, 74 windows each.
- Prediction check: Ours 0.168 to 0.105, 0.195 to 0.142, 0.231 to 0.136 (falls of 0.063, 0.054, 0.095); VICReg +0.005, +0.056, +0.019. Window share (standardized, train): Ours epoch 6 0.775 / 0.749 / 0.711 over seeds 0-2, seed 0 epoch 15 0.838; VICReg epoch 8 seed 0 0.789. "We read" marks an interpretation that was not tested directly.
- Figure 2: `results/seeds_summary.md` and the 48 probe.json files identified there. Figure 3: `results/variance_tree.md`, `results/figures_v3/variance_tree_epochs.pdf`.

## Section 6.4 (What the mean readout throws away)

- Validation numbers: `results/readout_ablation.md`, section A3b (computed after the Dec 12 submission). File names of the readouts: gap = mean, std only = std, mean+std = mean + std.
- A3b part 4, input statistics with no encoder: std 0.1253, mean 0.5897. Part 1, three seeds: Random init mean 0.4732 +- 0.0092, std 0.1411 +- 0.0039; Ours mean 0.2619 +- 0.0144, std 0.1560 +- 0.0091, mean + std 0.1580 +- 0.0025; VICReg mean 0.2653 +- 0.0193, std 0.2836 +- 0.0029, mean + std 0.2057 +- 0.0043.
- A3b part 3, seed 0, std readout over training: VICReg 0.1288 (epoch 2), 0.3291 (epoch 15); Ours 0.1504 (epoch 6), 0.2004 (epoch 15). The reason offered for VICReg is a hypothesis without an intervention; supporting but correlational: `results/vicreg-ep8/seed0/collapse.json` per-position std 1.00 to 1.04 in every dimension.
- Test (`results/readout_test.md`, mean of the two probes, three seeds where given): Ours mean 0.2990 +- 0.0258, std 0.1699 +- 0.0060; VICReg mean 0.2988 +- 0.0153, std 0.3225 +- 0.0079; Random init std 0.1440 +- 0.0047; input statistics std 0.1534. 13 feature sets x 3 readouts = 39 files, each scored once; list committed before any test feature was computed (`results/readout_test_prereg.md`).
- A3b part 5, train out-of-fold, mean to mean + std (seed 0): Random init 0.5674 to 0.2044, Ours 0.3409 to 0.2217, VICReg 0.3396 to 0.2752, Input statistics 0.7936 to 0.2173.
- The identity used in the text: for one window, the sum over channels of the squared std readout equals that window's within-window term of Eq. 1 (population std over the 196 positions, as in `scripts/export_stats.py`).
- Figure 4: `results/readout_ablation.md` A3b, `results/figures_v3/readout_vs_epoch.pdf`.

## Section 7 (Discussion, limitations, broader impact)

- Three effects: validation means over three seeds Ours 0.2619, VICReg 0.2652, No reg. 0.3601, SIGReg 0.3602, SVReg 0.3907 (`results/seeds_summary.md`); Ours mean readout 0.2619 to std 0.1560 on validation (`results/readout_ablation.md` A3b part 1), 0.2990 to 0.1699 on test (`results/readout_test.md`).
- Future direction (trajectory identity only, never parameter values) was not run. Supporting numbers: Section 6.3 (0.71 to 0.78 of the pooled variance is between windows of one trajectory).
- Seed 0, validation to test: Ours 0.2644 to 0.3130 (+0.049), VICReg 0.2714 to 0.3070 (+0.036) (`results/test_table.md`).
- SIGReg limit: Das and Chaudhari 2026 (arXiv 2611.31216), Sec. 2.1 and Fig. 2d, checked in the paper: a larger batch makes SIGReg's test discriminative, more slices do not, and it is weaker at higher dimension. Our SIGReg sees 8 samples of dimension 25,088 per microbatch.
- Broader impact controls: input statistics std 0.1253 validation / 0.1534 test, Random init std 0.1411 / 0.1440, best trained encoder 0.1560 / 0.1699 (`results/readout_ablation.md` A3b, `results/readout_test.md`).
