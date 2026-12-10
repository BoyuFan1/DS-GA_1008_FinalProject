"""Collapse diagnostics for exported embeddings (.npz in score.py's format).

Usage: python scripts/diagnostics.py run_a.npz run_b.npz ... [--split val] [--out results/collapse] [--tag NAME]

For each file, reads X_<split>: (N, d), the pooled embedding score.py probes, and
computes analysis.collapse.collapse_report. If a token file <run>_tokens.npz sits
next to <run>.npz (written by scripts/export_npz.py --tokens), it also reads
Z_tokens_<split>: (N*H*W, d), every spatial position of the encoder's feature map
as one row, and reports the same metrics on it: the regularizers act on these
tokens, the probes see their spatial average.

Writes <out>/<tag>_<split>.json ({"runs": {run: {"pooled": {...}, "tokens": {...}}}})
and overlaid spectrum and per-dimension std figures per level
(<tag>_<split>[_tokens]_spectrum.{png,pdf}, <tag>_<split>[_tokens]_dim_std.{png,pdf}).
The run name is the file name without .npz. Only train and val are allowed: the
test split is for score.py --test alone.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.collapse import collapse_report
from analysis.plots import plot_dim_std, plot_spectrum

ARRAYS = ("per_dim_std", "spectrum")
LEVELS = ("pooled", "tokens")


def load_pooled(path: Path, split: str) -> np.ndarray:
    """Read X_<split>: (N, d) from one exported .npz."""
    with np.load(path) as data:
        return data[f"X_{split}"]


def tokens_path(path: Path) -> Path:
    """<run>.npz -> <run>_tokens.npz, the optional per-position export of the same run."""
    return path.with_name(f"{path.stem}_tokens.npz")


def load_tokens(path: Path, split: str, max_rows: int, seed: int = 0) -> np.ndarray | None:
    """Read Z_tokens_<split>: (N*H*W, d) if the token file exists; at most max_rows rows, drawn at random."""
    if not tokens_path(path).exists():
        return None
    with np.load(tokens_path(path)) as data:
        Z = data[f"Z_tokens_{split}"]
    if len(Z) > max_rows:
        Z = Z[np.sort(np.random.default_rng(seed).choice(len(Z), max_rows, replace=False))]
    return Z


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--out", type=Path, default=Path("results/collapse"))
    ap.add_argument("--tag", default="diagnostics", help="prefix of every output file")
    ap.add_argument("--max-token-rows", type=int, default=400_000,
                    help="random subsample of token rows above this (val has 1,776 x 196 = 348,096)")
    args = ap.parse_args()

    runs = {level: {} for level in LEVELS}
    for path in args.paths:
        runs["pooled"][path.stem] = load_pooled(path, args.split)
        tokens = load_tokens(path, args.split, args.max_token_rows)
        if tokens is not None:
            runs["tokens"][path.stem] = tokens

    summary = {name: {} for name in runs["pooled"]}
    for level, level_runs in runs.items():
        for name, Z in level_runs.items():
            report = collapse_report(Z)
            summary[name][level] = {k: v for k, v in report.items() if k not in ARRAYS}

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.tag}_{args.split}"
    Path(f"{stem}.json").write_text(json.dumps({"split": args.split, "runs": summary}, indent=2))
    for level, level_runs in runs.items():
        if level_runs:
            suffix = "" if level == "pooled" else f"_{level}"
            plot_spectrum(level_runs, f"{stem}{suffix}_spectrum")
            plot_dim_std(level_runs, f"{stem}{suffix}_dim_std")

    print(f"{'run':<24} {'level':<7} {'N':>8} {'d':>5} {'RankMe':>8} {'dead':>5} "
          f"{'std_max':>9} {'std_med':>9} {'top1':>6} {'top10':>6}")
    for name, levels in summary.items():
        for level, r in levels.items():
            print(f"{name:<24} {level:<7} {r['n']:8d} {r['d']:5d} {r['rankme']:8.2f} {r['n_dead_dims']:5d}"
                  f" {r['std_max']:9.3g} {r['std_median']:9.3g} {r['var_top1']:6.3f} {r['var_top10']:6.3f}")
    print(f"wrote {stem}.json and figures")


if __name__ == "__main__":
    main()
