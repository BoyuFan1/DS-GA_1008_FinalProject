# HPC task: all official comparison runs on NYU HPC Cloud Bursting

## Team split (Dec 10)
- **Fermat**: code, configs and specs (`setup` branch), local 4090 for fast development of our own criterion; local seed-0 runs are a fallback for the Saturday video.
- **HPC owner (this document)**: every official comparison run, on one kind of GPU (A100), so hardware is not a variable in the results table.
- **Figures + report**: all plots from `results/` via `analysis/plots.py`, ICML report skeleton in `report/`, slides skeleton for the 4-minute video.
- Whoever finishes first joins the criterion work.

Goal: run every method with **seeds 0, 1 and 2** on HPC with exactly the same code and configs as the frozen tags (`runs-v1` for VICReg / SIGReg / no regularizer, `runs-v2` adds SVReg), so we can report mean ± spread over 3 seeds. About 13 jobs of ~3 h each (~40 GPU h of the 300 h quota), submitted in parallel.

Read `AGENTS.md` first (team rules). Everything below is also fine to hand to your own AI assistant.

## Timeline
- **Now** (doesn't depend on our code): steps 1-3 (access, environment, data). Expect 1-2 h.
- **When the tag `runs-v1` exists** (the frozen code + configs of the local seed-0 runs; we'll ping the group, likely tonight): steps 4-6. Use exactly that tag: `git fetch --tags && git checkout runs-v1`.
- Target: all runs finished by **Sat Dec 12, noon** so they make it into the video.

## 1. Access
- Only through Open OnDemand: https://ood.burst.hpc.nyu.edu/ (NYU VPN when off campus; try an incognito window if the portal misbehaves). No direct SSH.
- Start a Jupyter session, open a **terminal** inside it. All commands below run there.
- Slurm account for every job: `ds_ga_1008_002-2026fa` (300 GPU h per student). Do **not** use the Torch cluster.

## 2. Environment (Apptainer + conda overlay, per project.pdf p.5)
- Follow NYU's "Apptainer with Conda" instructions. Overlay templates: `/share/apps/overlay-fs-ext3`, OS images: `/share/apps/images` (pick a recent Ubuntu + CUDA image).
- Inside the overlay: Python 3.11, then install PyTorch and the pinned packages from our repo:
  ```bash
  git clone https://github.com/BoyuFan1/DS-GA_1008_FinalProject.git
  cd DS-GA_1008_FinalProject
  git fetch origin && git checkout setup
  pip install -r requirements.txt   # see ENV.md: torch is the CUDA build, install it from the PyTorch index first
  pip install -e .
  ```
- Check: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` on a GPU node prints `True`.
- Write down every command you ran in `docs/hpc.md` (we need it for the reproducibility checklist).

## 3. Data
- Download active_matter on HPC (don't upload from a laptop): Hugging Face `polymathic-ai/active_matter`, ~52 GB, e.g. with `hf download polymathic-ai/active_matter --repo-type dataset --local-dir <DIR>/active_matter`.
- Set `JEPA_CKPT_DIR` to a checkpoint folder whose path does **not** contain the letters `seed` (train.py sends such runs to a different W&B project, `physics-jepa-seeds`). Our W&B project: entity `yy5915-new-york-university`, project `physics-jepa` (ask Fermat for an invite).
- Set `THE_WELL_DATA_DIR=<DIR>` so that `$THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}/*.hdf5` exists. Check the file counts match ours (ask in the group).

## 4. Slurm script
Write `scripts/slurm/train.sbatch` that takes a config path and a seed, and runs inside the overlay. Requirements:
```bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --gres=gpu:1
#SBATCH --requeue            # spot instances get preempted; Slurm resubmits the job
#SBATCH --time=...           # ~4 h per 15-epoch run should be plenty; adjust after the first run
```
- The job must **resume from its own latest checkpoint** after a requeue (our training code supports resume; see `ENV.md` / ask in the group for the exact flag).
- Log the GPU type and wall-clock time (the code already logs these to W&B / the run folder).
- Watch for the idle-GPU kill (20 min): don't leave interactive GPU sessions idle.

## 5. Smoke test
- One short run of `configs/noreg.yaml`, seed 0 (a few hundred steps). Report steps/s and peak memory in the group **by Fri Dec 11 noon**, so we know the A100 speed and that the environment works.

## 6. The runs
> Replaced on Dec 12 by the last section, "Seeds 0-2 for every method".

- **Tag `runs-v1`**: `configs/vicreg.yaml`, `configs/sigreg.yaml`, `configs/noreg.yaml` × seeds 0, 1, 2 (9 jobs). **Do not change anything else** in the configs (precision, epochs, normalization must match, or the comparison is invalid).
- The seed-0 runs double as a hardware check: we compare them with the local 4090 seed-0 runs to measure the 4090 vs A100 difference.
- Write one script that submits all jobs at once (e.g. `scripts/slurm/submit_all.sh`), so they run in parallel.
- **Tag `runs-v2`** (adds SVReg only; the other methods' code paths are unchanged): SVReg has no established weight for this setting (the paper tunes lambda in 1-100 per task, and its squared hinge pulls weaker than VICReg's linear one), so:
  1. seed 0 with `configs/svreg.yaml` (svreg_coeff 40) **and** seed 0 with the override `train.svreg_coeff=100` (2 jobs);
  2. pick the weight with the lower val MSE (tell the group), then run seeds 1 and 2 at that weight (2 more jobs).
  Report both seed-0 results; the sweep goes into the report.
- For each finished run: export embeddings with `scripts/export_npz.py`, score on **val only** with `python score.py <file>.npz` (never `--test`), and run `scripts/diagnostics.py`. Append the numbers to `results/baselines.md` (same format as seed 0).
- **Back up** every finished run's checkpoint and `.npz` to the team Google Drive folder (they are small, ~tens of MB): HPC scratch can be purged.
- Push only code/docs/small result files on your own branch (`hpc-runs`) and open a PR. Never commit data, checkpoints or .npz files.

## Seeds 0-2 for every method (Dec 12; replaces the job list of section 6)

The 13-job list of section 6 (tags `runs-v1` / `runs-v2`, SVReg weight sweep) is **replaced** by the 15 jobs below. **All three seeds run on HPC**, so the multi-seed table comes from one GPU type (A100). HPC seed 0 also serves as the 4090 vs A100 reproducibility check against our local seed-0 runs (`results/epoch_curve.md`; one difference: our local Ours seed 0 ran 6 epochs and was then resumed to 15 on the same schedule, HPC runs all 15 in one go). SVReg needs no sweep any more: its weight is fixed in `configs/svreg.yaml`.

| batch | when | configs | seeds | jobs |
|---|---|---|---|---|
| 1 (priority) | now, all finished by **Tue Dec 15** | `configs/pooledvc-s4.yaml` (our criterion, "Ours"), `configs/vicreg.yaml` | 0, 1, 2 | 6 |
| 2 | start only after batch 1, finished by **Thu Dec 17** | `configs/sigreg.yaml`, `configs/svreg.yaml`, `configs/noreg.yaml` | 0, 1, 2 | 9 |

Every job: 15 epochs, a checkpoint every epoch, exactly the config file as it is (each one is the config of our local seed-0 run; the only override is the seed and `train.save_every=1`). Earlier estimate in this doc: ~3 h per job, so ~45 GPU h of the 300 h quota.

### Code
Tag **`runs-v4`**. Its training code is the same as `runs-v1`/`runs-v2` for VICReg, SIGReg, SVReg and no regularizer (the additions since then only act when `train.pooled_reg` is in the config); it adds `scripts/epoch_curve.py --suffix`.
```bash
git fetch --tags origin && git switch -c hpc-runs runs-v4
```

### Environment
```bash
export THE_WELL_DATA_DIR=<DIR>               # contains active_matter/data/{train,valid,test}
export JEPA_CKPT_DIR=/scratch/<netid>/jepa   # absolute; must NOT contain the letters "seed" (see W&B below)
export WANDB_ENTITY=yy5915-new-york-university
export PYTHONPATH=$PWD                       # repo root
```

### Train (one command per job, inside the sbatch script of section 4)
```bash
python -m physics_jepa.train_jepa configs/<method>.yaml seed=<k> train.save_every=1
#   <method>: pooledvc-s4 | vicreg (batch 1); sigreg | svreg | noreg (batch 2)    <k>: 0 | 1 | 2
```
- Requeue / resume as in section 4: keep `#SBATCH --requeue`. The configs have `train.resume: true`, so the **same command** continues from `$JEPA_CKPT_DIR/active_matter-4frames-cnn-jepa-<method>-seed<k>/last.pt` (written every 10 optimizer updates and at the end of each epoch). Never change the command between attempts: a resume with a different `train` section is refused.
- Saved encoders: `ConvEncoder_<e>.pth` = after e+1 epochs, for e = 1..14 (the baseline code never saves after epoch 1); `last.pt` holds epoch 15.
- Dry run on our 4090 (Dec 12): each of the five commands with `seed=1 train.save_every=1` started and finished its first batch.

### W&B gotcha
`physics_jepa/train.py` logs to project `physics-jepa`, **unless `JEPA_CKPT_DIR` contains the letters `seed`**, in which case it silently switches to `physics-jepa-seeds`. Keep "seed" out of that path. The W&B run name does not include the seed or the machine: the three seeds and our local seed 0 all appear as `active_matter-4frames-cnn-jepa-<method>`; tell them apart with the config columns `seed` and `gpu_name` (A100 vs RTX 4090).

### Per-epoch val evaluation (after a job has finished all 15 epochs)
The same script as our local epoch curve (`results/epoch_curve.md`): for each saved encoder after 2, 4, ..., 14 and 15 epochs it exports embeddings (eval mode, fp32, no input noise), scores them with `score.py` on **val** and computes the collapse metrics (`analysis/collapse.py` via `scripts/diagnostics.py`). It needs a GPU (~one val export per epoch, two at a time); it skips epochs whose encoder is not saved yet and reuses epochs already evaluated, so it can be rerun after every finished job.
```bash
python scripts/epoch_curve.py --methods pooledvc-s4 vicreg --seed <k> --suffix hpc                 # batch 1
python scripts/epoch_curve.py --methods sigreg svreg noreg --seed <k> --suffix hpc                  # batch 2
```
- Always pass `--suffix hpc`: it keeps every HPC result in its own folders and never touches the local seed-0 results. Without it, seed 0 would overwrite `results/<method>/seed0`, `results/<method>-ep<E>/seed0` and `results/epoch_curve.md`.
- Do not pass `--commit` (it pushes the current branch from inside the script); commit by hand on `hpc-runs`.
- Dry run on our 4090: both commands parse and find nothing to evaluate in an empty `JEPA_CKPT_DIR`.

### Expected layout
```text
results/<method>-ep<E>-hpc/seed<k>/     E in 2, 4, 6, 8, 10, 12, 14, 15
    probe.json  collapse.json  run.json  pca_val.csv
    spectrum_pooled.csv  spectrum_tokens.csv  dim_std_pooled.csv  dim_std_tokens.csv
results/epoch_curve-hpc-seed<k>.md      per-epoch table and best epoch per method for that seed
embeddings/<method>-ep<E>-hpc-seed<k>.npz, _tokens.npz, .json     never commit (~190 MB per epoch, mostly _tokens.npz)
```
Commit `results/` only (small files), push `hpc-runs`, open a PR. Back up checkpoints and `.npz` files to the team Drive as in section 6; the `_tokens.npz` files can be deleted once the run's results folders exist.

### Never run `--test`
`score.py --test` is run by Fermat only. The per-epoch script scores val only.
