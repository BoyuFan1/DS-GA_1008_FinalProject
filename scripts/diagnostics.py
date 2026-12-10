"""Collapse diagnostics for exported embeddings (.npz in score.py's format).

Usage: python scripts/diagnostics.py run_a.npz run_b.npz ... [--split val] [--out results/collapse] [--tag NAME]

For each file, reads X_<split>: (N, d), computes analysis.collapse.collapse_report,
and writes <out>/<tag>_<split>.json (scalars per run) plus the overlaid spectrum
and per-dimension std figures (<tag>_<split>_spectrum.{png,pdf},
<tag>_<split>_dim_std.{png,pdf}). The run name is the file name without .npz.
Only train and val are allowed: the test split is for score.py --test alone.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.collapse import collapse_report
from analysis.plots import plot_dim_std, plot_spectrum

ARRAYS = ("per_dim_std", "spectrum")


def load_split(path: Path, split: str) -> np.ndarray:
    """Read X_<split>: (N, d) from one exported .npz."""
    with np.load(path) as data:
        return data[f"X_{split}"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--out", type=Path, default=Path("results/collapse"))
    ap.add_argument("--tag", default="diagnostics", help="prefix of every output file")
    args = ap.parse_args()

    runs = {path.stem: load_split(path, args.split) for path in args.paths}
    summary = {}
    for name, Z in runs.items():
        report = collapse_report(Z)
        summary[name] = {k: v for k, v in report.items() if k not in ARRAYS}

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.tag}_{args.split}"
    Path(f"{stem}.json").write_text(json.dumps({"split": args.split, "runs": summary}, indent=2))
    plot_spectrum(runs, f"{stem}_spectrum")
    plot_dim_std(runs, f"{stem}_dim_std")

    print(f"{'run':<24} {'N':>6} {'d':>5} {'RankMe':>8} {'dead':>5} {'top1':>6} {'top10':>6}")
    for name, r in summary.items():
        print(f"{name:<24} {r['n']:6d} {r['d']:5d} {r['rankme']:8.2f} {r['n_dead_dims']:5d}"
              f" {r['var_top1']:6.3f} {r['var_top10']:6.3f}")
    print(f"wrote {stem}.json and figures")


if __name__ == "__main__":
    main()
