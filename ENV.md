# Environment

Exact commands that built the environment every reported number comes from.
Versions are pinned in `requirements.txt` (generated from `pip freeze` of this env).

## Local machine (reference)

- Windows 11 Pro, NVIDIA GeForce RTX 4090 (24 GB), driver 621.47
- conda 24.7.1 (Miniconda), Python 3.11.18
- PyTorch 2.11.0 built for CUDA 12.8 (`torch.version.cuda == "12.8"`)

## Build the env

```bash
conda create -y -n dljepa python=3.11
conda activate dljepa
python -m pip install --upgrade pip
pip install -r requirements.txt        # torch comes from the cu128 index named inside the file
pip install -e . --no-deps             # installs physics_jepa and analysis (pyproject.toml)
conda env config vars set PYTHONUTF8=1 # Windows: logs redirected to a file are GBK otherwise, and the
conda activate dljepa                  # baseline's model summary (a "✓") crashes the run
```

Check it:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q                              # analysis toolkit tests, no data or GPU needed
```

## Data

`THE_WELL_DATA_DIR` must point to the folder that contains `active_matter/data/{train,valid,test}`.
No path is hard-coded anywhere.

```bash
# Windows (PowerShell), local copy
$env:THE_WELL_DATA_DIR = "D:\data\the_well"
# Linux / NYU HPC
export THE_WELL_DATA_DIR=/scratch/$USER/data
```

Checkpoints go to `JEPA_CKPT_DIR` (default `./checkpoints`), one folder per run name and seed.

```bash
export JEPA_CKPT_DIR=/scratch/$USER/fall26/checkpoints   # HPC
```

Expected content (checked on the local copy): 45 / 16 / 21 HDF5 files with
175 / 24 / 26 trajectories of 81 frames at 256 x 256, which gives
12,950 / 1,776 / 1,924 windows of 4 + 4 frames, as `score.py` expects.

## NYU HPC Cloud Bursting (A100 40 GB)

Same `requirements.txt` (the cu128 wheels exist for Linux) inside the course's
Apptainer + conda overlay; see `project.pdf`, section 5. Slurm account
`ds_ga_1008_002-2026fa`, partition `c12m85-a100-1`, and every job script needs
`#SBATCH --requeue` (spot instances). A requeued job reruns the same command: with
`train.resume: true` (all our configs) it continues from `last.pt` in the run's folder.
