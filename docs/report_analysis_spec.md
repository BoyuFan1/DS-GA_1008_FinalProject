# Report analysis spec (executed by Claude Code on Fermat's 4090)

Purpose: produce the last numbers, tables and figures the final report needs (`docs/report_outline.md`). **No new methods and no new training of our method.** Everything is analysis of existing checkpoints, plus one optional seed queue for the baselines.

Work in the criterion worktree on branch `criterion-v0` (`git pull` first). Precondition: the four seed runs (Ours + VICReg, seeds 1 and 2) are finished and `results/seeds_summary.md` is pushed. If not, finish that first.

## Rules
- **Never run `score.py --test`**, and never read the test split in any new script. All new numbers are val (or train, where stated).
- Do not modify `score.py`. Do not touch seed-0 results, `embeddings/3_People.npz`, or `results/test_*.md`.
- The method is frozen. No retraining of Ours, no coefficient changes.
- Collapse metrics go through `analysis/collapse.py`, plots through `analysis/plots.py` (add functions there; no notebook re-implementations). Tests for every new metric function.
- Method display names: `Ours (pooled VC)`, `VICReg`, `SIGReg`, `SVReg`, `No reg.`, `Random init`.
- Commit small result files only (CSV / JSON / MD / PDF / PNG). No force-push. `git pull --rebase` before every push.

## Checkpoints used
"Best-epoch set" (seed 0, frozen on Dec 12): Random init, VICReg ep 8, SIGReg ep 10, SVReg ep 15, No reg. ep 8, Ours ep 6.
"Epoch series": Ours and VICReg, seed 0, every epoch that has a saved checkpoint; plus Ours ep 15.

## Order of work
GPU first, so the optional queue (A6) can start early:
1. All exports needed by A1 and A3 (well under 1 GPU hour).
2. Launch A6 in the background if it is still wanted (ask Fermat in the STOP-0 line below).
3. A1, A2, A3 on CPU, then **STOP 1**.
4. A4, A5, final push.

**STOP 0 (one line, do not wait for an answer longer than it takes to finish the exports):** report which epochs have checkpoints for Ours and VICReg (seeds 0, 1, 2), what `ids` in the npz encodes (trajectory id? window index?), and whether per-position features can be exported for train as well as val.

---

## A1. Variance tree (the main new analysis)

Question: Ours raises the between-window variance of the pooled vectors. Is that variance about the labels, or about something else (time evolution inside a trajectory, differences between trajectories with the same parameters)? Our hypothesis for why kNN degrades after epoch 6 is that the added variance is label-irrelevant.

Input per checkpoint: pooled embeddings `X: (N, 128)` (eval mode, no noise), labels `y: (N, 2)`, trajectory id per row. Combination id = the unique (alpha, zeta) pair.

Nested decomposition of the total sum of squares of `X` around the grand mean (exact identity, cross terms vanish):

```
SS_total = SS_combo + SS_traj|combo + SS_window|traj
SS_combo        = sum_c  N_c * ||mu_c - mu||^2            (between parameter combinations: label-relevant)
SS_traj|combo   = sum_t  N_t * ||mu_t - mu_c(t)||^2       (between trajectories with the same parameters)
SS_window|traj  = sum_n  ||x_n - mu_t(n)||^2              (between windows of one trajectory: time evolution)
```

Compute it two ways and report the three shares (each / SS_total) for both:
- **raw**: on `X` as exported;
- **standardized**: after per-dimension z-scoring with train statistics (this is the space the kNN probe measures distances in; on train the share is then the mean over dimensions of the per-dimension share).

Also save the per-dimension shares (128 rows).

Splits: **train** is primary (175 trajectories, 45 combinations, so all three levels are identifiable). On **val** (24 trajectories) report within-trajectory vs between-trajectory, and the combination split only if some combination has at least 2 val trajectories.

Run on: the best-epoch set, and the epoch series for Ours and VICReg. If seeds 1 and 2 have per-epoch checkpoints, run the epoch series for them too (same code, cheap).

Function: `analysis/collapse.py::variance_tree(X, traj_ids, combo_ids, standardize_with=None) -> dict`, with a test that the three parts sum to the total and a toy case with known shares.

Outputs:
- `results/variance_tree/<method>_seed<k>_ep<E>.json`, `results/variance_tree.md` (one table: method, epoch, three shares raw, three shares standardized, plus the existing between-window share of per-position variance and val kNN / linear MSE next to them).
- `results/figures_v3/variance_tree_methods.pdf|png`: stacked bars of the three standardized shares, one bar per method at its best epoch (train).
- `results/figures_v3/variance_tree_epochs.pdf|png`: two panels, x = epoch; top: standardized `SS_combo` share for Ours and VICReg (seed band if seeds exist); bottom: val kNN MSE for the same runs.

Write the prediction into `results/variance_tree.md` **before** looking at the numbers: "If the hypothesis holds, the standardized combo share of Ours falls from epoch 6 to epoch 15 while VICReg's stays roughly flat." Then state plainly whether it held.

## A2. Error anatomy (why is the absolute error high?)

Question: every method, including the VICReg baseline, sits around 0.3 test MSE. Where does that error live?

Script `scripts/error_anatomy.py`. Reproduce the probe pipeline of `score.py` without editing it (import its functions if possible; otherwise re-implement and **assert** that the aggregate val MSE matches the number `score.py` prints, to 1e-4, for linear and kNN). Get per-sample val predictions for alpha and zeta from both probes, with the hyperparameters `score.py` selects.

For Random init, VICReg ep 8 and Ours ep 6 (seed 0), report:
1. MSE split by target (alpha vs zeta) and by probe.
2. MSE per (alpha, zeta) combination as a 5 x 9 grid. Val covers at most 24 cells; mark the rest empty. To fill the whole grid, also compute out-of-fold predictions on **train** with 5-fold GroupKFold by trajectory (same hyperparameters), and plot that grid too. Label clearly which is which.
3. MSE as a function of the window's start index inside its trajectory (0..73).
4. Trajectory-aggregated MSE: average the per-window predictions of each trajectory, compare with the label. (Analysis only; the official protocol is per window.)

Outputs: `results/error_anatomy/*.csv`, `results/error_anatomy.md` (3-5 sentence reading of what the grids show), `results/figures_v3/error_map.pdf|png` (grids for zeta, kNN and linear, VICReg and Ours), `results/figures_v3/error_vs_time.pdf|png`.

## A3. Readout headroom (same encoder, no retraining)

Question: the probes see a 128-d global average of a 128 x 14 x 14 map, which discards the within-window variance (99.5% under VICReg). Is label information being thrown away at the readout?

For Random init, VICReg ep 8 and Ours ep 6 (seed 0), export train + val embeddings with four readouts and score each on **val** with `score.py` (d <= 1024):

| name | readout | d |
|---|---|---|
| gap | global average (must reproduce the existing val numbers exactly) | 128 |
| mean+std | per-channel mean and std over the 196 positions | 256 |
| pool2x2 | 2 x 2 adaptive average pooling | 512 |
| pool2x2+std | pool2x2 concatenated with 2 x 2 block std | 1024 |

Output: `results/readout_ablation.md` (linear / kNN / mean, alpha and zeta separately). This is report-only: it does not change our submission, and no test numbers are produced.

## STOP 1
Post one summary block for Fermat to paste back to the planning thread:
- variance tree: the table for the best-epoch set, the Ours and VICReg epoch series, and whether the prediction held;
- error anatomy: alpha vs zeta, the three worst and three best grid cells, the time trend, trajectory-aggregated MSE;
- readout: the 3 x 4 table of val means;
- anything that looked wrong.
Then continue with A4 and A5 without waiting.

## A4. Report tables
`scripts/make_report_tables.py` reads `results/` and writes `results/report_tables.md` (no hand-typed numbers):
- **Table 1**: Random init, No reg., VICReg, SIGReg, SVReg, Ours at best epochs, seed 0: val linear / kNN (alpha, zeta, mean), test mean from `results/test_table.md`, RankMe pooled / per-position, between-window share. If A6 finishes, add mean ± std columns over seeds for val.
- **Table 2**: Ours vs VICReg over seeds 0-2: val linear / kNN / mean as mean ± std at the frozen epochs (6 and 8) and at each seed's own best epoch; test (seed 0 only).
- **Table 3**: the 6-epoch ablation from `results/criterion_screen.md` with descriptive row labels and the VICReg 6-epoch reference. Read each run's actual config and add a `queue` column (on / off) and a `based on` note: s4 is the final method (add, no queue); s1 is add with queue; s2 (replace), s3 (variance only), s5 (correlation), s6 (covariance x25) and s7 (coefficient 13.5) are variants of s1. Do not label a row from memory; columns val linear / kNN / mean, pooled RankMe, between-window share.

## A5. Compute accounting
`results/compute_table.md`: one row per training run that produced a reported number (method, seed, epochs, GPU, wall-clock hours, peak memory, precision), plus one line for the screening runs and one for total GPU hours including restarts. Source: `run.json` / W&B. Say explicitly that all runs used one local RTX 4090.

## A6. Optional: baseline seeds (drop without regret)
Seeds 1 and 2 for SIGReg, SVReg and No reg., 15 epochs, same configs and tags as their seed-0 runs, `train.save_every=1`, suffix `local` (6 runs, about 16 GPU hours). After each run: `scripts/epoch_curve.py` (val only). Append to `results/seeds_summary.md` at each method's frozen epoch (SIGReg 10, SVReg 15, No reg. 8). If a run fails twice or the machine is needed, stop the queue and leave Table 1 at seed 0.

## Done means
`results/variance_tree.md`, `results/error_anatomy.md`, `results/readout_ablation.md`, `results/report_tables.md`, `results/compute_table.md` and `results/figures_v3/` are pushed to `criterion-v0`, all tests pass, and no script in this spec reads the test split.
