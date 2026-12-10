# Phase 1 spec: baseline pipeline end to end (target: Fri Dec 11 night)

Context: read `AGENTS.md` and `project.pdf` first. The team repo currently holds only the course starter files (project.pdf, score.py, train_activematter_fall26.yaml). No training code yet.
Machine: Windows, RTX 4090 24 GB. Data: `THE_WELL_DATA_DIR=D:\data\the_well` (contains `active_matter/data/{train,valid,test}/*.hdf5`).

Work in this order. **Stop and report to me at each STOP before continuing.**

## 0. Branch, baseline import, team rules
- Create branch `setup` from `main`. All Phase 1 work happens there; nothing goes to `main` without my OK (teammates share this repo).
- Commit 1: import github.com/helenqu/physical-representation-learning **unchanged** (a snapshot of its files, not its git history), message `Import baseline helenqu/physical-representation-learning@<full sha>`. Tag this commit `baseline`. Keep the course starter files.
- Commit 2: `AGENTS.md` (team rules for every AI tool and human), `CLAUDE.md` (only imports `@AGENTS.md`), `docs/`, `.gitignore` (data, checkpoints, *.npz, wandb/, outputs/).
- Push the branch `setup` and the tag `baseline` to origin, so teammates can see them. Do not open or merge a PR into `main` yet.

## 1. Environment
- Dedicated conda env `dljepa` (PyTorch with CUDA matching the 4090), install the baseline's requirements. Write `ENV.md` (exact commands) and `requirements.txt` (pinned).

## 2. Read the code and explain it to me  — STOP
Answer, with file:line references:
1. Where the training loss is built (physics_jepa/model.py): the prediction term, VICReg, SIGReg. Exact formulas as implemented.
2. What tensor the anti-collapse term acts on: the encoder's spatial feature map (shape?) or a pooled vector? Targets f(y), predictions g(f(x)), or both?
   Over **how many samples** are its statistics (std, covariance, SIGReg slices) computed: one micro-batch of `batch_size: 8`, the accumulated 256, or spatial positions counted as samples? (Batch-statistics regularizers get weak at small batch, see docs/related_work.md.)
3. How the data loader builds samples: context/target frames, window stride, frame spacing (can it skip frames, i.e. take every s-th frame?), crop, normalization. Tensor shape of one batch.
4. How to run with **no** anti-collapse term (is `std_coeff: 0, cov_coeff: 0` enough, or is there a switch?), and how SIGReg is selected (`bcs_coeff`, `num_slices`?).
5. Checkpoint / resume, W&B logging, seeds: what exists, what is missing.
6. Anything that will break on Windows.

## 3. Configs for the three baselines
- `configs/vicreg.yaml`, `configs/sigreg.yaml`, `configs/noreg.yaml`, derived from `train_activematter_fall26.yaml`. Identical except the anti-collapse settings. Windows paths via env vars, not hard-coded. Each config must also run unchanged on NYU HPC (Linux, A100 40GB) given the same env vars.

## 4. Smoke test — STOP
- Run 1 epoch of VICReg (or a fixed number of steps if an epoch is too long). Report: steps/s, projected time per epoch and for 30 epochs, peak VRAM, GPU utilization (is the data loader the bottleneck? if so, propose fixes: num_workers, caching).
- From that, a compute table: hours per full run on the 4090, how many runs fit by Sat Dec 12 evening, and which runs should go to a teammate on HPC instead.

## 5. Export embeddings for score.py
- `scripts/export_npz.py --ckpt ... --out team.npz [--pool avg|avg2x2]`: frozen encoder, every window of train/val/test exactly as `score.py`'s docstring requires (X_*, y_* raw alpha/zeta, ids_* as "file:object:t0", num_frames). Default pooling: global average over space; d must be <= 1024.
- Validate with a **randomly initialized** encoder: run `python score.py random_init.npz` on val only. This also gives our "nothing learned" floor. Never run `--test`.
- Check and report: does score.py accept a num_frames other than 4, and frame spacing > 1? (Needed for a later ablation; do not implement it now.)

## 6. Shared analysis toolkit (the whole team imports this)
- `analysis/collapse.py`, pure functions on `Z: (N, d)` (numpy or torch), shapes in every docstring:
  - `per_dim_std(Z) -> (d,)`
  - `singular_spectrum(Z) -> (min(N, d),)`: singular values of the column-centered Z, descending.
  - `rankme(Z) -> float`: exp of the entropy of the normalized singular values (Garrido et al. 2022; the same quantity as Roy & Vetterli's effective rank). Range 1..min(N, d).
  - `collapse_report(Z) -> dict`: all of the above plus the number of near-dead dimensions (std below a threshold) and the share of variance in the top 1 / top 10 directions.
- `analysis/plots.py`: one fixed style (fonts, colors, sizes fit for the ICML template). `plot_spectrum({run_name: Z, ...})` overlays runs on a log scale; `plot_dim_std({...})` sorted per-dimension std. Saves PNG + PDF.
- `scripts/diagnostics.py run_a.npz run_b.npz ...`: thin CLI over the two modules; writes figures and a JSON summary to `results/`.
- Tests in `tests/test_collapse.py` on synthetic data with known answers: isotropic Gaussian (RankMe close to d), exact rank-k matrix (RankMe <= k, spectrum zero after k), constant matrix (fully collapsed). Run them before trusting any plot.

## 7. Then (after my OK) full baseline runs
- Epoch budget decided from step 4. Same seed, same everything, three runs. Export, score on val, diagnostics for each. Summarize in `results/baselines.md`.

## Later (not Phase 1)
- An overnight run queue: a list of configs that runs one after another unattended, resumes after a crash, and writes a morning summary (val MSE + collapse report per run). Design it after the baselines work.
