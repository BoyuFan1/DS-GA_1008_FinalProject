# Criterion v0 spec: between-sample regularizer with a queue

Status: DRAFT for discussion (Fermat + Oak), 2026-12-11. Executor: Claude Code in VS Code. Follow AGENTS.md.
Working name: `pooled_vc` (rename later). Stop at every **STOP** and report.

## Why (the finding this fixes)

score.py probes the POOLED vector of each window: `zbar_n = mean over the 14x14 positions of the encoder
feature map`, shape (128,). By the law of total variance, per channel:
token variance = between-sample variance (variance of zbar_n over windows) + mean within-image variance.
Between-sample share on val, seed 0 (from results/<run>/seed0/dim_std_*.csv):

| run | between share |
|---|---|
| random_init | 1.8% |
| vicreg | 0.41% |
| sigreg | 8.0% |
| svreg | 3.6% |

VICReg's std/cov terms run on token rows (8 windows x 196 positions), so they are satisfied by spatial
variation inside one window and never ask different windows to differ. Fix: regularize the pooled vectors
across samples. Problem: a micro-batch has 8 windows, so their covariance has rank <= 7 out of 128.
Fix for that: a FIFO queue of recent pooled vectors (detached) to estimate the statistics.

## Method

In `JepaTrainer.pred_fn`, after the forward pass (encoder outputs `ctx_embed`, `tgt_embed`: (B, 128, T, 14, 14)
or (B, 128, 14, 14); check and document):

1. `p = cat([pool(ctx_embed), pool(tgt_embed)])`: (2B, 128) with gradient. `pool` = mean over all
   non-batch, non-channel axes, same as the export used for score.py (verify they match).
2. `A = cat([p, queue])`: (2B + K_filled, 128). Queue: (K, 128) fp32 buffer, detached, FIFO.
3. On A (fp32, autocast off), centered with A's mean:
   - `var_term = mean_c relu(gamma - sqrt(var_c(A) + 1e-4))`, gamma = 1.0
   - `cov_term = sum of squared off-diagonal entries of cov(A) / 128` (single group; N >> 128 now)
   - `R = var_coeff * var_term + cov_coeff_pooled * cov_term`
4. Gradient dilution: only the 2B current rows carry gradient, each with weight ~1/N. Multiply R by
   `N / (2B)` before adding it (flag `pooled_reg.rescale`, default true). Log the unscaled terms.
5. `loss_dict['loss'] += pooled_reg.coeff * R_scaled`. Log `pooled_var_term`, `pooled_cov_term`,
   `pooled_std_mean` (mean per-dim std of A), `queue_fill`.
6. Enqueue `p.detach()` AFTER computing R, only in training (`torch.is_grad_enabled()` and module.training).
   Never touch the queue in val. Until the queue holds >= 64 rows, compute on what exists (p alone at step 0).
7. The token-level loss (`loss_fn`) is unchanged; variants switch its std/cov coefficients on or off.
   Add `pooled_reg.use_cov` (true) so the cov term can be switched off (S3).

Config (`train.pooled_reg`): `enabled` (false), `coeff` (1.0), `var_coeff` (1.0), `cov_coeff` (1.0),
`gamma` (1.0), `queue_size` (2048), `rescale` (true). Queue is saved in last.pt (see Screening).

Staleness note (for the report): weights change only at optimizer updates (every 32 micro-batches).
K = 2048 with 16 rows per micro-batch = 128 micro-batches = at most 4 updates old, out of ~750 updates
in 15 epochs. No momentum encoder needed (MoCo needs one because its queue spans thousands of updates).

Tests (`tests/`): pooled shapes; queue FIFO order and size cap; no queue update in eval/no_grad; R is
smaller for an isotropic N(0, I) batch than for a rank-1 batch; gradient reaches only current rows;
existing 39 tests still pass.

**STOP 1**: report the diff, shapes, where pooling happens, test results. Do not train yet.

## Calibration (no full run)

Run 50 micro-batches for S1 and S2 (below) with `coeff = 1`. Report, at those steps, the gradient norm on
encoder params of: prediction MSE term, token VICReg terms (S1), and R_scaled. Propose `coeff` so that
R's gradient norm is about the size of the token VICReg std term's in the vicreg baseline.

**STOP 2**: report the norms and the proposed coeff.

## Screening (4090; HPC not confirmed yet)

Short runs: keep `num_epochs: 15` (same cosine schedule as the baselines) but stop after 6 epochs
(add `train.stop_after_epochs`, default null). Because the schedule is the 15-epoch one, PROMOTING a
screening run = resuming it from its last.pt to epoch 15 (9 more epochs), identical to a full run.
Save the pooled_reg queue in last.pt so the resume is exact (this overrides "queue is not checkpointed"). Then export (eval, no noise), score.py on val, diagnostics.
Same seed 0, same everything else as runs-v2 / svreg config.

`c` = the coeff chosen at STOP 2 (gradient-norm calibration, so every variant starts at a comparable
strength). Each screening run ~75 min (6 epochs + export + score). Plan (Fermat, 12-11): pick the variant
first at c, train the best 1-2 fully, coefficients later (only as the tail of tonight's queue).

Stage 1, variants at c:

| id | token VICReg (std/cov) | pooled cov term | queue | question it answers |
|---|---|---|---|---|
| S1 add | on (40/2) | on | 2048 | does adding the between-sample term help VICReg? |
| S2 replace | off (0/0) | on | 2048 | is the between-sample term enough on its own? |
| S3 add-varonly | on (40/2) | off | 2048 | does pooled decorrelation matter (kNN, dimensional collapse)? |
| S4 add-noqueue | on (40/2) | on | 0 | does the queue matter (rank <= 15 without it)? |

Stage 2, promote: resume the Stage-1 top-1, then top-2, from epoch 6 to 15 (~1.8 h each), seed 0.

Stage 3 (tail, keeps the GPU busy; not needed for the Dec 12 video): coefficient sweep of the top-1
variant at the 6-epoch length, pooled coeff 0.3c, 3c, then 10c.
Extra seeds are NOT run here: seeds 1, 2 of our method and the baselines go to HPC on a tag.

Ranking rule everywhere: mean of val linear MSE and val kNN MSE (val only; test is never touched).

Overnight queue (one script, `scripts/run_queue_criterion.py`, never idles the GPU; each run auto
export + score(val) + diagnostics + commit/push results, like run_pipeline.py). Stages chain
automatically using the ranking rule. Stages 1-2 ~8.5 h, Stage 3 ~3.5 h. At the end write results/criterion_screen.md:
all short runs + the 6-epoch baseline references, sorted, with between_share and RankMe columns, and
which runs were promoted.

If a run crashes or produces NaN, log it, skip it, and continue the queue.

References at the same budget, no training: baselines save `ConvEncoder_{epoch}.pth` with 0-based epoch
when (epoch+1) % 2 == 0, so `ConvEncoder_5.pth` = after 6 epochs (the length the baseline paper pretrained). Export + score + diagnostics those for
vicreg, sigreg, svreg, noreg (seed 0). Checkpoints live in the main worktree's checkpoints/ (use absolute
paths; also point dataset_cache at the main worktree to avoid a rebuild).

Diagnostics for every row: linear and kNN (alpha, zeta, mean), pooled and token RankMe, and the NEW metric
`between_share` = sum_c var(pooled)_c / sum_c var(tokens)_c, added to analysis/collapse.py and to
results/<run>/collapse.json and baselines.md.

Tag `runs-v3` on the commit that the queue runs (after STOP 2), push it: HPC runs seeds 1, 2 from it.

Order: STOP 2 OK -> export the 6-epoch references first (minutes) -> launch the overnight queue.
**STOP 3** is the morning report: results/criterion_screen.md plus the full-run table.

## Analysis A1: is the information there, just badly shaped? (CPU, run in parallel with the queue)

Hypothesis: SIGReg/SVReg have good linear but bad kNN because pooled variance sits in 1-2 directions
(dimensional collapse); per-dim StandardScaler does not undo correlation, so kNN distances are dominated by
one non-label direction. Test without training: for each existing val/train npz (random_init, vicreg,
sigreg, noreg, svreg seed 0), PCA-whiten X (fit on TRAIN X only, no labels; keep components with
eigenvalue > 1e-6 x max), then run score.py's own kNN and Ridge code on the whitened X (val only).
Prediction: kNN of sigreg/svreg improves a lot, linear barely changes (Ridge is already
rotation-aware). Write results/analysis_whitening.md: table of kNN/linear before vs after per run.
This is an ANALYSIS for the report, not a change to the submitted pipeline.

## Git

`git worktree add ../DS-GA_1008_FinalProject-criterion -b criterion-v0 setup` (inside the Deep Learning
folder). Commit per step. Results to results/<run>/seed0/ as for the baselines, run names `pooledvc-s1` ... `pooledvc-s4`, sweep runs `pooledvc-s<k>-c<value>`
(short runs suffixed `-ep6`), full runs `pooledvc-s<k>`, results under results/<run>/seed<n>/. Push the branch; no merge.
