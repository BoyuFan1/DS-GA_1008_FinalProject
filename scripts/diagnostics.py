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

With --run-dir DIR (one .npz only), also writes the run's plot-ready files to DIR:
collapse.json (scalar metrics per level, between_share, PCA variance shares), spectrum_<level>.csv,
dim_std_<level>.csv, and pca_<split>.csv (pooled embeddings on their top two principal
axes, with each sample's id, alpha and zeta).
"""

import argparse
import csv
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from analysis.collapse import between_share, collapse_report, pca_2d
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


def write_csv(path: Path, header: list[str], rows: Iterable[Iterable[object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([f"{v:.8g}" if isinstance(v, float) else v for v in row] for row in rows)


def write_run_dir(run_dir: Path, path: Path, split: str, reports: dict[str, dict], between: float | None) -> None:
    """Plot-ready files of one run (module docstring). reports: level -> collapse_report of that level;
    between: between_share of the run (None without tokens)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for level, r in reports.items():
        write_csv(run_dir / f"spectrum_{level}.csv", ["index", "singular_value"],
                  ((i, float(v)) for i, v in enumerate(r["spectrum"])))
        write_csv(run_dir / f"dim_std_{level}.csv", ["dim", "std"],
                  ((i, float(v)) for i, v in enumerate(r["per_dim_std"])))
    with np.load(path) as data:
        X, y, ids = data[f"X_{split}"], data[f"y_{split}"], data[f"ids_{split}"]   # (N, d), (N, 2), (N,)
    coords, pca_share = pca_2d(X)                                                   # (N, 2), (2,)
    write_csv(run_dir / f"pca_{split}.csv", ["id", "pc1", "pc2", "alpha", "zeta"],
              ((str(i), float(c[0]), float(c[1]), float(l[0]), float(l[1])) for i, c, l in zip(ids, coords, y)))
    summary = {level: {k: v for k, v in r.items() if k not in ARRAYS} for level, r in reports.items()}
    (run_dir / "collapse.json").write_text(json.dumps(
        {"split": split, "source": path.as_posix(), **summary, "between_share": between,
         "pca_pooled_variance_share": [float(v) for v in pca_share]}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--out", type=Path, default=Path("results/collapse"))
    ap.add_argument("--tag", default="diagnostics", help="prefix of every output file")
    ap.add_argument("--max-token-rows", type=int, default=400_000,
                    help="random subsample of token rows above this (val has 1,776 x 196 = 348,096)")
    ap.add_argument("--run-dir", type=Path, help="also write this run's plot-ready files here (one .npz only)")
    args = ap.parse_args()
    if args.run_dir is not None and len(args.paths) != 1:
        ap.error("--run-dir takes exactly one .npz")

    runs = {level: {} for level in LEVELS}
    for path in args.paths:
        runs["pooled"][path.stem] = load_pooled(path, args.split)
        tokens = load_tokens(path, args.split, args.max_token_rows)
        if tokens is not None:
            runs["tokens"][path.stem] = tokens

    reports = {name: {} for name in runs["pooled"]}
    for level, level_runs in runs.items():
        for name, Z in level_runs.items():
            reports[name][level] = collapse_report(Z)
    summary = {name: {level: {k: v for k, v in r.items() if k not in ARRAYS} for level, r in levels.items()}
               for name, levels in reports.items()}
    shares = {name: between_share(runs["pooled"][name], Z) for name, Z in runs["tokens"].items()}

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.tag}_{args.split}"
    Path(f"{stem}.json").write_text(json.dumps(
        {"split": args.split, "runs": {name: {**levels, "between_share": shares.get(name)}
                                       for name, levels in summary.items()}}, indent=2))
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
    for name, share in shares.items():
        print(f"{name:<24} between_share {share:.4f} (pooled variance / token variance)")
    print(f"wrote {stem}.json and figures")
    if args.run_dir is not None:
        write_run_dir(args.run_dir, args.paths[0], args.split, reports[args.paths[0].stem],
                      shares.get(args.paths[0].stem))
        print(f"wrote {args.run_dir}")


if __name__ == "__main__":
    main()
