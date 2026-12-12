"""Train -> export -> score (val) -> diagnostics, for a list of configs, one after another.

Usage:
  python scripts/run_pipeline.py configs/vicreg.yaml configs/sigreg.yaml configs/noreg.yaml [--seed 0]
  python scripts/run_pipeline.py --floor configs/vicreg.yaml      # randomly initialized encoder, no training

For each config: trains with python -m physics_jepa.train_jepa (resume is on, so a crash is retried from
last.pt), exports embeddings of the final encoder with scripts/export_npz.py (+ val tokens), scores them
on val with score.py, runs scripts/diagnostics.py, and appends one row to results/baselines.md.
A finished run (last.pt at the final epoch) is not trained again. score.py runs on val only.

Each run also gets results/<run_name>/seed<seed>/ with small plot-ready files: probe.json (val MSE of
alpha and zeta, linear and kNN, chosen penalty and k), run.json (epochs, val loss, GPU hours, peak
memory, commit), and from scripts/diagnostics.py --run-dir: collapse.json (RankMe and stds, pooled and
tokens), spectrum_<level>.csv, dim_std_<level>.csv, pca_val.csv (2-D PCA of pooled val embeddings with
alpha and zeta). With --commit, these files and results/baselines.md are committed after every run, the
branch is rebased on origin (git pull --rebase) and pushed. The rebase is skipped, and the results stay
committed locally, if origin changed code this queue runs (QUEUE_CODE) or the rebase conflicts.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

from physics_jepa.run_utils import LAST_CHECKPOINT
from physics_jepa.utils.hydra import compose

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results" / "baselines.md"
EMBEDDINGS = Path("embeddings")  # relative to REPO: score.py echoes the path, and REPO may contain spaces
TRAIN_ATTEMPTS = 3
QUEUE_CODE = ("physics_jepa/", "configs/", "analysis/", "score.py", "requirements.txt",
              "scripts/run_pipeline.py", "scripts/export_npz.py", "scripts/diagnostics.py")
HEADER = """# Baseline results (val)

Written by `scripts/run_pipeline.py`, one row per run, in the order the runs finished.
Probes: `python score.py <npz>` (val only; Ridge and kNN on z-scored labels, MSE of alpha and zeta,
hyperparameters picked on val). Embeddings: final encoder, eval mode, no input noise, global average
pooling (d = 128). Collapse: `analysis/collapse.py` on val, pooled vectors (N = 1,776) and spatial
tokens (N = 1,776 x 196); dead = std <= 1e-3 x max std; between share = sum of pooled variances / sum of
token variances (the between-window part of the token variance). Hours and peak memory from the run's metrics.jsonl.

| run | seed | epochs | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | RankMe pooled | RankMe tokens | between share | dead pooled | std max / median pooled | std max / median tokens | val loss | GPU h | peak GB | commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
"""


def run(cmd: list[str], log: Path | None = None) -> subprocess.CompletedProcess:
    """Run a command from the repo root; stdout+stderr to `log` if given, else captured."""
    print(f"[{datetime.now():%H:%M}] {' '.join(cmd)}", flush=True)
    if log is None:
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    with open(log, "a", encoding="utf-8") as out:
        return subprocess.run(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)


def run_dir_of(cfg) -> Path:
    """The training run's folder, named as physics_jepa/train.py names it when train.resume is on."""
    name = f"{cfg.dataset.name}-{cfg.dataset.num_frames}frames-{cfg.model.name}-jepa-{cfg.train.run_name}"
    return REPO / cfg.out_path / f"{name}-seed{cfg.seed}"


def finished(run_dir: Path, num_epochs: int) -> bool:
    last = run_dir / LAST_CHECKPOINT
    return last.exists() and torch.load(last, map_location="cpu", weights_only=False)["epoch"] >= num_epochs


def train(config: Path, overrides: list[str], run_dir: Path, num_epochs: int) -> None:
    for attempt in range(1, TRAIN_ATTEMPTS + 1):
        if finished(run_dir, num_epochs):
            return
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        code = run([sys.executable, "-m", "physics_jepa.train_jepa", str(config), *overrides],
                   log=run_dir.parent / f"{run_dir.name}.train.log").returncode
        print(f"training attempt {attempt} exited with {code}", flush=True)
    if not finished(run_dir, num_epochs):
        raise RuntimeError(f"{run_dir} did not finish after {TRAIN_ATTEMPTS} attempts")


def score_val(npz: Path) -> dict[str, float]:
    """score.py on val -> its row: linear/kNN MSE per parameter, means, chosen penalty and k."""
    out = run([sys.executable, "score.py", str(npz)])
    row = next(line for line in out.stdout.splitlines() if line.startswith(str(npz)))
    fields = row.split()
    if len(fields) != 10:
        raise RuntimeError(f"score.py: {row}\n{out.stderr}")
    keys = ("F", "linear_alpha", "linear_zeta", "linear", "penalty", "knn_alpha", "knn_zeta", "knn", "k")
    return dict(zip(keys, map(float, fields[1:])))


def diagnostics(npz: Path, tag: str, run_dir: Path) -> dict:
    out = run([sys.executable, "scripts/diagnostics.py", str(npz), "--split", "val", "--tag", tag,
               "--run-dir", str(run_dir)])
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    print(out.stdout, flush=True)
    return json.loads((REPO / "results" / "collapse" / f"{tag}_val.json").read_text())["runs"][npz.stem]


def run_facts(run_dir: Path | None) -> dict:
    """Last val loss, GPU hours and peak memory from metrics.jsonl (empty for the random-init floor)."""
    if run_dir is None:
        return {}
    lines = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
    end = [d for d in lines if d.get("event") == "end"][-1]
    return {"val_loss": [d for d in lines if "val/loss" in d][-1]["val/loss"],
            "hours": end["compute/hours"], "peak_gb": end["compute/peak_mem_alloc_gb"]}


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


def commit_label() -> str:
    """Short commit of the code that produced a row, +dirty if tracked files had uncommitted changes
    (untracked files, such as new results, do not count)."""
    commit = git("rev-parse", "--short=7", "HEAD").stdout.strip() or "unknown"
    return commit + ("+dirty" if git("status", "--porcelain", "--untracked-files=no").stdout.strip() else "")


def write_run_files(out_dir: Path, npz: Path, name: str, seed: int, epochs: str, s: dict, facts: dict) -> None:
    """probe.json and run.json of one run (module docstring). run.json records both the commit of the code
    that exported the embeddings (from export_npz.py's <npz>.json) and the commit that wrote these files."""
    export = json.loads((REPO / npz.with_suffix(".json")).read_text())
    probe = {"split": "val",
             "linear": {"alpha": s["linear_alpha"], "zeta": s["linear_zeta"], "mean": s["linear"],
                        "ridge_penalty": s["penalty"]},
             "knn": {"alpha": s["knn_alpha"], "zeta": s["knn_zeta"], "mean": s["knn"], "k": int(s["k"])}}
    run_info = {"run": name, "seed": seed, "epochs": int(epochs), "num_frames": int(s["F"]),
                "export_commit": export["git_commit"][:7] + ("+dirty" if export["git_dirty"] else ""),
                "results_commit": commit_label(), "date": datetime.now().isoformat(timespec="seconds"), **facts}
    (out_dir / "probe.json").write_text(json.dumps(probe, indent=2))
    (out_dir / "run.json").write_text(json.dumps(run_info, indent=2))


def commit_results(name: str, seed: int, out_dir: Path) -> None:
    """Commit results/baselines.md and the run's results folder (nothing else), then push the branch."""
    paths = [str(RESULTS.relative_to(REPO)), str(out_dir.relative_to(REPO))]
    git("add", "--", *paths)
    done = git("commit", "-m", f"Results: {name} seed {seed} (val probes, collapse diagnostics)\n\n"
               "Written by scripts/run_pipeline.py --commit.", "--", *paths)
    print(done.stdout or done.stderr, flush=True)
    print(push_results(), flush=True)


def push_results() -> str:
    """git pull --rebase origin <branch>, then push; returns what happened (module docstring).

    A teammate's merged PR makes origin newer than this checkout, and a plain push would be rejected.
    Pulling code into the checkout the queue runs from would change the remaining runs, so the rebase
    only goes ahead when origin's new commits leave QUEUE_CODE untouched.
    """
    branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if (fetched := git("fetch", "origin", branch)).returncode:
        return f"push skipped, fetch failed (results are committed locally):\n{fetched.stderr}"
    upstream = git("diff", "--name-only", f"HEAD...origin/{branch}").stdout.split()
    if touched := [p for p in upstream if p.startswith(QUEUE_CODE)]:
        return (f"push skipped: origin/{branch} changed code this queue runs ({', '.join(touched)}); "
                "results are committed locally")
    if (rebased := git("pull", "--rebase", "--autostash", "origin", branch)).returncode:
        git("rebase", "--abort")
        return f"push skipped, rebase failed (results are committed locally):\n{rebased.stderr}"
    pushed = git("push", "origin", branch)
    return "pushed" if pushed.returncode == 0 else f"push failed (results are committed locally):\n{pushed.stderr}"


def append_row(name: str, seed: int, epochs: str, s: dict, c: dict, facts: dict) -> None:
    if not RESULTS.exists():
        RESULTS.write_text(HEADER, encoding="utf-8")
    p, t = c["pooled"], c.get("tokens", {})

    def tok(key: str, fmt: str) -> str:
        return format(t[key], fmt) if t else "-"

    row = (f"| {name} | {seed} | {epochs} | {s['linear_alpha']:.4f} | {s['linear_zeta']:.4f} | {s['linear']:.4f} "
           f"| {s['knn_alpha']:.4f} | {s['knn_zeta']:.4f} | {s['knn']:.4f} | {p['rankme']:.2f} | {tok('rankme', '.2f')} "
           f"| {format(c['between_share'], '.4f') if c.get('between_share') is not None else '-'} "
           f"| {p['n_dead_dims']} | {p['std_max']:.3g} / {p['std_median']:.3g} "
           f"| {tok('std_max', '.3g')} / {tok('std_median', '.3g')} "
           f"| {format(facts['val_loss'], '.4f') if facts else '-'} | {format(facts['hours'], '.2f') if facts else '-'} "
           f"| {format(facts['peak_gb'], '.1f') if facts else '-'} | {commit_label()} |\n")
    with open(RESULTS, "a", encoding="utf-8") as f:
        f.write(row)


def evaluate(name: str, seed: int, epochs: str, export_args: list[str], run_dir: Path | None,
             commit: bool = False) -> None:
    npz = EMBEDDINGS / f"{name}-seed{seed}.npz"
    if run([sys.executable, "scripts/export_npz.py", *export_args, "--out", str(npz), "--tokens", "val"]).returncode:
        raise RuntimeError(f"export of {name} failed")
    out_dir = REPO / "results" / name / f"seed{seed}"
    scores, facts = score_val(npz), run_facts(run_dir)
    collapse = diagnostics(npz, f"{name}-seed{seed}", out_dir)
    write_run_files(out_dir, npz, name, seed, epochs, scores, facts)
    append_row(name, seed, epochs, scores, collapse, facts)
    print(f"appended {name} seed {seed} to {RESULTS} and wrote {out_dir}", flush=True)
    if commit:
        commit_results(name, seed, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--floor", action="store_true", help="evaluate a randomly initialized encoder instead of training")
    ap.add_argument("--commit", action="store_true", help="commit and push each run's results when it is done")
    args = ap.parse_args()
    if "THE_WELL_DATA_DIR" not in os.environ:
        ap.error("set THE_WELL_DATA_DIR")

    for config in args.configs:
        cfg = compose(str(config), [f"seed={args.seed}"])
        if args.floor:
            evaluate("random_init", args.seed, "0", ["--config", str(config), "--random-init", "--seed", str(args.seed)],
                     None, args.commit)
            continue
        run_dir = run_dir_of(cfg)
        train(config, [f"seed={args.seed}"], run_dir, cfg.train.num_epochs)
        evaluate(cfg.train.run_name, args.seed, str(cfg.train.num_epochs),
                 ["--config", str(run_dir / "config.yaml"), "--ckpt", str(run_dir / LAST_CHECKPOINT)], run_dir,
                 args.commit)


if __name__ == "__main__":
    main()
