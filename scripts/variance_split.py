"""Variance split figure: within- vs between-window variance of the val tokens over training (seed 0).

Usage: python scripts/variance_split.py [--out results/figures_v2/variance_split]

Also writes <out>_slides (.png, .pdf): the slide version, SLIDE_METHODS and random init in one zoomed panel.

For each method and each evaluated epoch (results/<method>-ep<E>/seed0/, E = 15: results/<method>/seed0/, the
layout of scripts/epoch_curve.py) it reads dim_std_pooled.csv and dim_std_tokens.csv (scripts/diagnostics.py, val)
and splits the token variance by the law of total variance (analysis.collapse.variance_split). One line per
method over the epochs, a star at its best epoch (BEST: lowest val mean, results/epoch_curve.md), random init as
a gray point; a second panel zooms on the methods in ZOOM. Prints the best-epoch points. Val only; no checkpoint or GPU needed.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from analysis.collapse import variance_split
from analysis.plots import plot_variance_split, plot_variance_split_slides

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
METHODS = ("vicreg", "sigreg", "svreg", "noreg", "pooledvc-s4")
EPOCHS = (2, 4, 6, 8, 10, 12, 14, 15)
FINAL_EPOCH = 15
BEST = {"vicreg": 8, "sigreg": 10, "svreg": 15, "noreg": 8, "pooledvc-s4": 6}   # frozen, results/epoch_curve.md
ZOOM = ("vicreg", "sigreg", "svreg", "pooledvc-s4")    # No reg.'s variance shrinks by ~5 decades: full panel only
SLIDE_METHODS = ("vicreg", "pooledvc-s4")
LABELS = {"pooledvc-s4": "Ours (pooled VC)", "vicreg": "VICReg", "sigreg": "SIGReg", "svreg": "SVReg",
          "noreg": "No reg."}


def run_dir(method: str, epoch: int) -> Path:
    return RESULTS / (method if epoch == FINAL_EPOCH else f"{method}-ep{epoch}") / "seed0"


def std_column(path: Path) -> np.ndarray:
    """dim_std_<level>.csv (columns dim, std) -> (d,) std."""
    with path.open(newline="") as f:
        return np.array([float(row["std"]) for row in csv.DictReader(f)])


def split(folder: Path) -> tuple[float, float] | None:
    """(within, between) of one results folder, or None if its dim_std csvs are missing."""
    pooled, tokens = folder / "dim_std_pooled.csv", folder / "dim_std_tokens.csv"
    if not (pooled.exists() and tokens.exists()):
        return None
    return variance_split(std_column(pooled), std_column(tokens))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RESULTS / "figures_v2" / "variance_split")
    args = ap.parse_args()
    paths, best = {}, {}
    for method in METHODS:
        points = {e: p for e in EPOCHS if (p := split(run_dir(method, e))) is not None}
        if BEST[method] not in points:
            raise FileNotFoundError(f"no dim_std csvs for {method} at its best epoch {BEST[method]}")
        epochs = sorted(points)
        paths[method] = (np.array([points[e][0] for e in epochs]), np.array([points[e][1] for e in epochs]))
        best[method] = points[BEST[method]]
        print(f"{LABELS[method]:<18} epochs {','.join(map(str, epochs))}")
    reference = split(RESULTS / "random_init" / "seed0")
    for path in plot_variance_split(paths, args.out, labels=LABELS, best=best, reference=reference,
                                    zoom=list(ZOOM)):
        print(f"wrote {path}")
    slides = args.out.with_name(f"{args.out.name}_slides")
    for path in plot_variance_split_slides({m: paths[m] for m in SLIDE_METHODS}, slides, labels=LABELS,
                                           best={m: best[m] for m in SLIDE_METHODS}, reference=reference):
        print(f"wrote {path}")
    rows = [("Random init", 0, *reference)] + [(LABELS[m], BEST[m], *best[m]) for m in METHODS]
    for label, epoch, within, between in rows:
        print(f"{label:<18} ep {epoch:>2}  within {within:.4g}  between {between:.4g}  "
              f"share {between / (within + between):.2%}")


if __name__ == "__main__":
    main()
