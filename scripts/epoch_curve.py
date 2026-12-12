"""Per-epoch val probe curve for model selection (val only; never --test).

Usage: python scripts/epoch_curve.py --methods pooledvc-s4 vicreg [...] [--seed 0] [--suffix hpc] [--parallel 2]
       [--commit]
Env: THE_WELL_DATA_DIR, JEPA_CKPT_DIR (absolute; holds the training runs).

For each method's run <JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-<method>-seed<seed>/ and each saved encoder,
ConvEncoder_{1,3,...,13}.pth (after 2, 4, ..., 14 epochs) and last.pt (after 15): export (eval, fp32, no input
noise, --tokens val) -> score.py on val -> diagnostics -> results/<method>-ep<E>/seed<seed>/, the layout of
scripts/run_pipeline.py. Existing results are reused: results/<method>-ep<E>/seed<seed>/ and, for E = 15,
results/<method>/seed<seed>/. Up to --parallel epochs are evaluated at once.

After each method, results/epoch_curve.md (every method in METHODS) and results/epoch_curve.png (+ .pdf;
FIGURE_METHODS, pooledvc-s4 labelled "Ours (pooled VC)", a star at each best epoch) and its slide version
results/figures_v2/epoch_curve_slides.png (+ .pdf, the left panel only) and epoch_curve_baselines.png (+ .pdf,
the same with BASELINES only) are rewritten from the methods
that have results (epochs whose encoder is not saved yet, e.g. of a paused run, are skipped); with --commit they are committed with the new results folders and pushed.
These figures and that table are the local seed-0 runs only. With another seed or a --suffix (runs made
elsewhere, e.g. --suffix hpc for NYU HPC), results go to results/<method>-ep<E>-<suffix>/seed<seed>/ (also for
E = 15), the table to results/epoch_curve-<suffix>-seed<seed>.md, and no figure is drawn, so the local seed-0 results
are never overwritten.
Best epoch: the lowest val mean = (linear + kNN) / 2 over all saved epochs, the same rule for every method.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import torch

from analysis.plots import plot_epoch_curve_slides, plot_epoch_curves
from run_pipeline import EMBEDDINGS, REPO, diagnostics, git, push_results, run, score_val, write_run_files

METHODS = ("pooledvc-s4", "vicreg", "pooledvc-s1", "sigreg", "svreg", "noreg")
EPOCHS = (2, 4, 6, 8, 10, 12, 14, 15)
FINAL_EPOCH = 15
FIGURE_METHODS = ("pooledvc-s4", "vicreg", "sigreg", "svreg", "noreg")   # the table has every method
PROBE_PANEL = ("pooledvc-s4", "vicreg")     # second panel of the figure: linear and kNN of these
LABELS = {"pooledvc-s4": "Ours (pooled VC)", "vicreg": "VICReg", "sigreg": "SIGReg", "svreg": "SVReg",
          "noreg": "No reg."}               # figure labels (baselines spelled as in make_figures)
TABLE = REPO / "results" / "epoch_curve.md"
FIGURE = REPO / "results" / "epoch_curve"
SLIDES = REPO / "results" / "figures_v2" / "epoch_curve_slides"
BASELINES = ("vicreg", "sigreg", "svreg", "noreg")   # the baselines-only slide
BASELINE_SLIDES = REPO / "results" / "figures_v2" / "epoch_curve_baselines"


def log(msg: str) -> None:
    print(f"[{datetime.now():%m-%d %H:%M}] {msg}", flush=True)


def checkpoint(run_dir: Path, epoch: int) -> Path:
    """The encoder after `epoch` epochs: ConvEncoder_<epoch - 1>.pth, or last.pt for the final epoch."""
    return run_dir / ("last.pt" if epoch == FINAL_EPOCH else f"ConvEncoder_{epoch - 1}.pth")


def available(run_dir: Path, epoch: int) -> bool:
    """The encoder after `epoch` epochs exists: its ConvEncoder file, or a last.pt that reached the final epoch
    (a run that is paused or still training has a last.pt from an earlier epoch)."""
    path = checkpoint(run_dir, epoch)
    if not path.exists():
        return False
    return epoch != FINAL_EPOCH or torch.load(path, map_location="cpu", weights_only=False)["epoch"] >= FINAL_EPOCH


def result_dirs(method: str, epoch: int, seed: int, suffix: str = "") -> list[Path]:
    """Folders that may hold this epoch's results, the one new results are written to first."""
    dirs = [REPO / "results" / f"{method}-ep{epoch}{suffix}" / f"seed{seed}"]
    return dirs + ([REPO / "results" / method / f"seed{seed}"] if epoch == FINAL_EPOCH and not suffix else [])


def table_path(seed: int, suffix: str) -> Path:
    """results/epoch_curve.md for the local seed-0 runs, results/epoch_curve<suffix>-seed<seed>.md otherwise."""
    return TABLE if (seed, suffix) == (0, "") else REPO / "results" / f"epoch_curve{suffix}-seed{seed}.md"


def load_row(method: str, epoch: int, seed: int, suffix: str = "") -> dict | None:
    """One epoch's numbers from probe.json and collapse.json, or None if not evaluated yet."""
    for d in result_dirs(method, epoch, seed, suffix):
        if (d / "probe.json").exists() and (d / "collapse.json").exists():
            probe = json.loads((d / "probe.json").read_text())
            collapse = json.loads((d / "collapse.json").read_text())
            return {"epoch": epoch, "linear": probe["linear"]["mean"], "knn": probe["knn"]["mean"],
                    "knn_alpha": probe["knn"]["alpha"], "knn_zeta": probe["knn"]["zeta"],
                    "mean": (probe["linear"]["mean"] + probe["knn"]["mean"]) / 2,
                    "rankme_pooled": collapse["pooled"]["rankme"], "between_share": collapse.get("between_share"),
                    "source": str(d.parent.name)}
    return None


def evaluate(method: str, epoch: int, seed: int, run_dir: Path, suffix: str = "") -> Path:
    """export -> score (val) -> diagnostics -> results/<method>-ep<epoch><suffix>/seed<seed>/; returns that folder."""
    name = f"{method}-ep{epoch}{suffix}"
    npz = EMBEDDINGS / f"{name}-seed{seed}.npz"
    ckpt = checkpoint(run_dir, epoch)
    if run([sys.executable, "scripts/export_npz.py", "--config", str(run_dir / "config.yaml"), "--ckpt", str(ckpt),
            "--out", str(npz), "--tokens", "val"]).returncode:
        raise RuntimeError(f"export of {name} failed")
    out_dir = result_dirs(method, epoch, seed, suffix)[0]
    s = score_val(npz)
    diagnostics(npz, f"{name}-seed{seed}", out_dir)
    write_run_files(out_dir, npz, name, seed, str(epoch), s, {"checkpoint": ckpt.name})
    return out_dir


def curve(method: str, seed: int, suffix: str = "") -> list[dict]:
    return [r for e in EPOCHS if (r := load_row(method, e, seed, suffix)) is not None]


def best(rows: list[dict]) -> dict:
    """The row with the lowest val mean (ties: the earlier epoch)."""
    return min(rows, key=lambda r: (r["mean"], r["epoch"]))


def fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def render(curves: dict[str, list[dict]], seed: int, suffix: str = "") -> str:
    screening = (["`analysis/collapse.py` on val. source: the results folder (reused or new). pooledvc-s4 epochs 2-6 come",
                  "from its 6-epoch screening run, which the promotion resumed on the same schedule."] if (seed, suffix) == (0, "")
                 else ["`analysis/collapse.py` on val. source: the results folder (reused or new)."])
    out = [f"# Per-epoch val probe curve (seed {seed}{', runs ' + suffix.lstrip('-') if suffix else ''})", "",
           "Written by `scripts/epoch_curve.py`. Every row: the encoder saved after that many epochs of the",
           "15-epoch schedule (ConvEncoder_<E-1>.pth; 15 = last.pt), exported in eval mode without input noise, probed",
           "by score.py on **val** (never --test). mean = (linear + kNN) / 2. RankMe pooled and between share from",
           *screening, ""]
    for method, rows in curves.items():
        b = best(rows)["epoch"]
        out += [f"## {method}", "",
                "| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            mean = f"**{r['mean']:.4f}**" if r["epoch"] == b else f"{r['mean']:.4f}"
            out.append(f"| {r['epoch']} | {r['linear']:.4f} | {r['knn']:.4f} | {r['knn_alpha']:.4f} "
                       f"| {r['knn_zeta']:.4f} | {mean} | {r['rankme_pooled']:.2f} "
                       f"| {fmt(r['between_share'], '.4f')} | {r['source']} |")
        out.append("")
    out += ["## Best epoch by val mean per method", "",
            "Same rule for every method: the saved epoch with the lowest val mean (bold above).", "",
            "| method | best epoch | linear | kNN | mean | mean at 15 | epochs evaluated |", "|---|---|---|---|---|---|---|"]
    for method, rows in curves.items():
        b = best(rows)
        final = next((r["mean"] for r in rows if r["epoch"] == FINAL_EPOCH), None)
        out.append(f"| {method} | {b['epoch']} | {b['linear']:.4f} | {b['knn']:.4f} | **{b['mean']:.4f}** "
                   f"| {fmt(final, '.4f')} | {', '.join(str(r['epoch']) for r in rows)} |")
    return "\n".join(out) + "\n"


def publish(seed: int, suffix: str, commit: bool, method: str, new_dirs: list[Path]) -> None:
    """Rewrite the table (and, for the local seed-0 runs, the figures) from all results; commit and push them
    with the new folders."""
    curves = {m: rows for m in METHODS if (rows := curve(m, seed, suffix))}
    if not curves:
        log("no results yet, nothing written")
        return
    table = table_path(seed, suffix)
    table.write_text(render(curves, seed, suffix), encoding="utf-8")
    if (seed, suffix) != (0, ""):
        log(f"wrote {table.relative_to(REPO)}")
        figures = []
    else:
        figures = draw(curves)
        log(f"wrote {table.relative_to(REPO)} and {', '.join(str(p.relative_to(REPO)) for p in figures)}")
    if not commit:
        return
    paths = [str(p.relative_to(REPO)) for p in (table, *figures, *new_dirs)]
    git("add", "--", *paths)
    for _ in range(3):  # the criterion queue commits in the same checkout; wait out its index.lock
        done = git("commit", "-m", f"Results: epoch curve of {method}{suffix} seed {seed} (val probes per saved epoch)\n\n"
                   "Written by scripts/epoch_curve.py --commit.", "--", *paths)
        if done.returncode == 0 or "index.lock" not in done.stderr:
            break
        time.sleep(10)
    log((done.stdout or done.stderr).strip().splitlines()[0] if (done.stdout or done.stderr).strip() else "nothing to commit")
    log(push_results())


def draw(curves: dict[str, list[dict]]) -> list[Path]:
    """results/epoch_curve.png and the two slide versions from the local seed-0 curves; returns the saved paths."""
    shown = {m: rows for m, rows in curves.items() if m in FIGURE_METHODS}
    means = {m: ([r["epoch"] for r in rows], [r["mean"] for r in rows]) for m, rows in shown.items()}
    probes = {m: {p: ([r["epoch"] for r in shown[m]], [r[p] for r in shown[m]]) for p in ("linear", "knn")}
              for m in PROBE_PANEL if m in shown}
    stars = {m: (best(rows)["epoch"], best(rows)["mean"]) for m, rows in shown.items()}
    return [*plot_epoch_curves(means, probes, FIGURE, labels=LABELS, best=stars),
            *plot_epoch_curve_slides(means, SLIDES, labels=LABELS, best=stars),
            *plot_epoch_curve_slides({m: means[m] for m in BASELINES if m in means}, BASELINE_SLIDES, labels=LABELS,
                                     best={m: stars[m] for m in BASELINES if m in stars},
                                     title="Baselines: val MSE, mean of linear and kNN", ncol=4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", required=True, choices=METHODS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="", help="results folder suffix of runs made elsewhere, e.g. hpc")
    ap.add_argument("--parallel", type=int, default=2, help="epochs evaluated at once (GPU memory permitting)")
    ap.add_argument("--commit", action="store_true", help="commit and push after each method")
    args = ap.parse_args()
    args.suffix = f"-{args.suffix}" if args.suffix else ""
    for var in ("THE_WELL_DATA_DIR", "JEPA_CKPT_DIR"):
        if var not in os.environ:
            ap.error(f"set {var}")
    os.environ["PYTHONPATH"] = str(REPO)  # children import this checkout's code
    ckpt_dir = Path(os.environ["JEPA_CKPT_DIR"])
    for method in args.methods:
        run_dir = ckpt_dir / f"active_matter-4frames-cnn-jepa-{method}-seed{args.seed}"
        missing = [e for e in EPOCHS if load_row(method, e, args.seed, args.suffix) is None]
        todo = [e for e in missing if available(run_dir, e)]
        log(f"{method}: evaluating epochs {todo or 'none'} (the others are reused"
            + (f"; not saved yet: {[e for e in missing if e not in todo]})" if len(todo) < len(missing) else ")"))
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = {e: pool.submit(evaluate, method, e, args.seed, run_dir, args.suffix) for e in todo}
        new_dirs = []
        for e, f in futures.items():
            try:
                new_dirs.append(f.result())
            except Exception as exc:  # noqa: BLE001 - a failed epoch is logged and left out of the curve
                log(f"{method} epoch {e} failed: {exc!r}")
        publish(args.seed, args.suffix, args.commit, method, new_dirs)


if __name__ == "__main__":
    main()
