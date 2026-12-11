# AGENTS.md: DL Fall 2026 final project (anti-collapse criterion for a JEPA on active_matter)

Rules for every AI coding agent (Claude Code, Codex, Cursor, Copilot, ...) and every human on this team. `CLAUDE.md` just imports this file; edit only this one.

Team of 3. Goal: design our own anti-collapse term R(Z) for the baseline JEPA, compare it with VICReg, SIGReg and no regularizer, and explain *why* it helps through careful experiments. The spec is `project.pdf`; the official scorer is `score.py`. When in doubt, the spec wins over this file.

## Hard rules (breaking any of these = 0 on the project)
- Train the encoder from scratch. Never load pretrained weights of any kind.
- Only the active_matter dataset. No external data.
- Never use the labels alpha / zeta to train the encoder. Labels are used only by the frozen-encoder probes.
- Model weights are updated on the **train** split only. `valid` is for tuning and model selection. `test` is touched only by `python score.py --test` for final numbers; never run it unless a human asks.
- Total parameters < 100M. The model must stay a JEPA (encoder f, predictor g, loss = prediction term + lambda * R(Z)).
- Evaluation is fixed: frozen encoder, linear (Ridge) + kNN regression on z-scored alpha, zeta, MSE, via `score.py`. No MLP heads, no attentive pooling, no fine-tuning. Do not modify `score.py`.

## What we are graded on (keep the repo aligned with this)
- **Performance**: val/test MSE of the linear + kNN probes from `score.py`; the leaderboard ranks by test MSE. We do not have to beat VICReg/SIGReg.
- **Scientific rigor & analysis**: ablations, methodological novelty of our criterion, comparison against VICReg, SIGReg and no regularizer, justified design choices, collapse metrics, and the failure cases of every criterion including the baselines. Novelty and analysis beat brute-force hyperparameter tuning.
- **Reproducibility & code quality**: clean, documented criterion code; experiment tracking (W&B); clear instructions to run the pipeline; efficient use of compute.
- **Report quality**: ICML 2026 template, 6-8 pages (lives in `report/`): method, experiments, ablations, analysis, compute accounting, limitations/ethics, real references only, related-work positioning, and a "Statement of Contributions" (what each member did, how we used LLMs).

## Deliverables
- **Dec 12, 11:59 PM**: 4-minute presentation video, `<team_name>.npz` (format in `score.py`), and the receipt line printed by `python score.py --test <team_name>.npz` (a human runs `--test`).
- **Dec 21, 11:59 PM**: report PDF + code, configs, saved backbone weights, logs, evaluation script, `ENV.md`, `requirements.txt` (one archive or the private repo link).

## Reproducibility checklist (must all be true before Dec 21)
1. Fixed seeds and determinism flags where feasible; seeds recorded in every log.
2. Our criterion's definition and coefficients, and any change to the encoder or predictor, documented.
3. Diff against the baseline (`git diff baseline`), including configs, plus the exact command line behind every reported number.
4. Compute accounting: GPU type, hours, peak memory, mixed precision on/off, for every run.
5. Representation learning and probing are separate stages (separate scripts, the probe never updates the encoder).
6. No pretrained weights loaded; no data other than active_matter.

## Git workflow
- `main` is shared and stays runnable. Never commit straight to `main`; never force-push a branch someone else uses.
- One branch per person or per experiment line (`setup`, `vicreg-runs`, `criterion-<name>`, ...). Merge into `main` through a pull request that a teammate has looked at.
- Commit messages say what changed and why. Results-producing commits mention the config they belong to.

### Commit conventions
1. **Branches.** `main` is updated only through pull requests. `setup` is the integration branch and is also updated only through pull requests; the one exception is the results the training queue commits automatically. Every piece of work gets its own git worktree and branch, named `<type>/<short-name>`, e.g. `feat/pooled-vicreg`, `fig/data-peek`, `docs/report-skeleton`.
2. **What goes into git.** Code, configs, tests, docs, small files under `results/` (CSV/JSON, each < 1 MB), and PNG/PDF figures under `report/figures/`. **Never in git:** data, checkpoints, `.npz`, `wandb/`, GIFs and videos, and any file > 5 MB. Those go to the team Google Drive; the PR states their Drive path.
3. **Commit message format.** `<type>(<scope>): <imperative summary, <= 72 characters>`, with `type` one of `feat`, `fix`, `exp`, `fig`, `docs`, `test`, `chore`, `results`. The body says why the change was made and how it was verified (tests run, which run, W&B link). The training queue's automatic commits use `results(<method>/seed<k>): val linear X kNN Y`.
4. **One commit, one change.** `pytest` passes before every commit. Every algorithmic change sits behind a config switch whose default keeps the current behavior. Do not reformat unrelated code.
5. **Pull requests** say what was done, why, and how it was verified. A PR is merged only after at least one other team member has reviewed it.
6. **Tag before formal runs.** The code for formal experiments is tagged (`runs-vN`) before the runs start; a tag, once set, never moves.
7. **AI-written commits** carry a `Co-Authored-By` trailer, so the report's LLM-usage statement can be traced.

## Repo layout
- The baseline code (github.com/helenqu/physical-representation-learning, pinned commit recorded in the commit message) is imported unchanged as ONE commit tagged `baseline`. We must submit a diff against it (`git diff baseline`), so **keep changes to baseline files minimal** and never refactor or reformat baseline code.
- Our anti-collapse criteria live in one module (e.g. `physics_jepa/criteria.py`), one function per criterion, selected by config.
- `configs/`: one YAML per experiment. `report/`: the ICML LaTeX report. `scripts/`: entry points (train, `export_npz.py`, diagnostics). `results/`: small CSV/JSON summaries only.
- `analysis/` is the team's **shared analysis toolkit**: `analysis/collapse.py` (metrics on an embedding matrix `Z: (N, d)`: per-dimension std, singular value spectrum, RankMe / effective rank) and `analysis/plots.py` (plots in one fixed style, several runs overlaid). Every number and figure about collapse goes through these two files: import them, never re-implement a metric or a plot style in a notebook. Changing a metric's definition is a team decision.
- Never commit data, checkpoints, .npz files or W&B folders (keep them in `.gitignore`).

## Environment
- Local: Windows, RTX 4090 (24 GB), dedicated conda env for this project. Teammates may use NYU HPC Cloud Bursting (A100 40GB, Slurm account in the spec, spot instances: checkpoint + resume, `#SBATCH --requeue`).
- Data: `THE_WELL_DATA_DIR` points to the folder that contains `active_matter/data/{train,valid,test}`. Never hard-code paths.

## Code style
- Small, readable functions. Every function touching tensors states the input and output **shapes** in its docstring or a comment (e.g. `Z: (B, d)`).
- Type hints, no dead code, no commented-out blocks, no print-debugging left behind.
- No new dependencies without asking.
- Match the baseline's conventions (naming, config system) instead of inventing new ones.

## Experiments
- Every run: its own config file, fixed seed recorded in the log, W&B tracking, checkpoint + resume support.
- Log for each run: GPU type, wall-clock hours, peak memory, mixed precision on/off (needed for compute accounting).
- Collapse diagnostics for every trained encoder, computed with `analysis/collapse.py` on the exported embeddings: per-dimension std, singular value spectrum, RankMe / effective rank.
- Compare criteria fairly: same encoder, predictor, epochs and data; report several seeds before claiming a difference.
- Ask before: changing the encoder or predictor architecture, launching anything expected to run more than ~1 hour, or deleting checkpoints.

## Honesty
- Never invent numbers, results or references. Every number in the report must come from a logged run.
