# HPC task: multi-seed baselines on NYU HPC Cloud Bursting

Owner: teammate A. Goal: run the three baselines (VICReg, SIGReg, no regularizer) with **seeds 1 and 2** on HPC, using exactly the same code and configs as the local seed-0 runs (git tag `runs-v1`), so we can report mean ± spread over 3 seeds.

Read `AGENTS.md` first (team rules). Everything below is also fine to hand to your own AI assistant.

## Timeline
- **Now** (doesn't depend on our code): steps 1-3 (access, environment, data). Expect 1-2 h.
- **When the tag `runs-v1` exists** (the frozen code + configs of the local seed-0 runs; we'll ping the group, likely tonight): steps 4-6. Use exactly that tag: `git fetch --tags && git checkout runs-v1`.
- Target: all 6 runs finished by **Sat Dec 12, noon** so they make it into the video.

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
- One short run of `configs/noreg.yaml`, seed 1 (a few hundred steps). Report steps/s and peak memory in the group, so we know the A100 speed.

## 6. The six runs
- `configs/vicreg.yaml`, `configs/sigreg.yaml`, `configs/noreg.yaml` × seeds 1, 2. **Do not change anything else** in the configs (precision, epochs, normalization must match the local runs, or the comparison is invalid).
- Submit them as 6 separate jobs so they run in parallel.
- For each finished run: export embeddings with `scripts/export_npz.py`, score on **val only** with `python score.py <file>.npz` (never `--test`), and run `scripts/diagnostics.py`. Append the numbers to `results/baselines.md` (same format as seed 0).
- Push only code/docs/small result files on your own branch (`hpc-runs`) and open a PR. Never commit data, checkpoints or .npz files.
