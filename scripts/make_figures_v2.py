"""Every report figure, regenerated from the plot-ready run files in results/ (v2).

Usage: python scripts/make_figures_v2.py [--results results] [--out report/figures] [--runs RUN ...]

scripts/make_figures.py of branch figures-report (7822ffd) with three changes for criterion-v0, whose
results/ holds many runs (every saved epoch of several methods): --runs picks the run folders to plot,
in that order (default: every run folder, in B's order); analysis/plots.py has eight color slots instead
of six; a run "<method>-ep<k>" keeps its method's color and is labelled "<Method> (ep k)".

Reads results/<run>/seed<k>/ as scripts/run_pipeline.py writes it (probe.json, collapse.json,
spectrum_pooled.csv, dim_std_pooled.csv, pca_val.csv); every chosen run folder with at least one seed
is plotted, and random_init is the reference floor. All numbers are on the val split. Bars show
the mean over the seeds found, with the sample std and one dot per seed once a run has two or
more; curves and PCA panels show each run's lowest seed. Every title says which seeds it shows.
Writes PNG + PDF to --out:

  spectrum_pooled       singular value spectrum of the pooled embeddings, sigma_k / sigma_1
  rankme                RankMe of the pooled vectors (what the probes see) vs the spatial tokens
  dim_std_pooled        per-dimension std of the pooled embeddings, sorted
  probe_mse             MSE of the linear and kNN probes, alpha and zeta, with the random-init floor
  pca_alpha, pca_zeta   pooled embeddings on their top two principal axes, colored by the label
  pca_time              the same points, colored by the window's start frame t0 in its trajectory
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis.plots import REFERENCE, plot_bars, plot_pca, plot_spectra, plot_stds

ORDER = ("vicreg", "sigreg", "noreg", "svreg")  # runs not listed follow in alphabetical order
SEED_DIR = re.compile(r"seed(\d+)")
LABELS = {"alpha": r"$\alpha$", "zeta": r"$\zeta$"}
PROBES = {"linear": "linear", "knn": "kNN"}


def find_runs(results: Path, only: list[str] | None = None) -> dict[str, list[Path]]:
    """results/<run>/seed<k>/ with a probe.json -> {run: seed folders by seed number}, in figure order.

    only: the runs to keep, in this order (random_init first); a run without a seed folder is an error.
    """
    runs: dict[str, list[Path]] = {}
    for probe in results.glob("*/seed*/probe.json"):
        if SEED_DIR.fullmatch(probe.parent.name):
            runs.setdefault(probe.parent.parent.name, []).append(probe.parent)
    if only is not None:
        if missing := [run for run in only if run not in runs]:
            raise ValueError(f"no {results}/<run>/seed<k>/probe.json for {missing}")
        order = [REFERENCE, *only] if REFERENCE in only else list(only)
    else:
        order = [REFERENCE, *ORDER, *sorted(set(runs) - {REFERENCE, *ORDER})]
    return {run: sorted(runs[run], key=lambda d: int(SEED_DIR.fullmatch(d.name)[1]))
            for run in order if run in runs}


def seed_numbers(dirs: list[Path]) -> list[int]:
    """seed<k> folders -> [k, ...]."""
    return [int(SEED_DIR.fullmatch(d.name)[1]) for d in dirs]


def split_note(runs: dict[str, list[Path]]) -> str:
    """'val, seed 0' when every run has the same single seed, else 'val, mean ± std over n seeds'."""
    seeds = {run: seed_numbers(dirs) for run, dirs in runs.items()}
    if all(len(s) == 1 for s in seeds.values()) and len({s[0] for s in seeds.values()}) == 1:
        return f"val, seed {next(iter(seeds.values()))[0]}"
    n = min(len(s) for s in seeds.values())
    return f"val, mean ± std over {n}+ seeds"


def lowest_seed_note(runs: dict[str, list[Path]]) -> str:
    """Title note of the figures that show each run's lowest seed (curves, PCA)."""
    lowest = {seed_numbers(dirs)[0] for dirs in runs.values()}
    return f"val, seed {lowest.pop()}" if len(lowest) == 1 else "val, lowest seed of each run"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_columns(path: Path, columns: list[str]) -> np.ndarray:
    """CSV with a header -> (rows, len(columns)) float64 array of the named columns."""
    with open(path, newline="", encoding="utf-8") as f:
        return np.array([[float(row[c]) for c in columns] for row in csv.DictReader(f)], dtype=np.float64)


def collapse_values(seeds: list[Path], level: str, key: str) -> np.ndarray:
    """(n_seeds,) collapse.json[level][key] of every seed that has that level."""
    reports = [read_json(d / "collapse.json") for d in seeds]
    return np.array([r[level][key] for r in reports if level in r], dtype=np.float64)


def probe_values(seeds: list[Path], probe: str, label: str) -> np.ndarray:
    """(n_seeds,) val MSE of one probe ("linear" or "knn") on one label ("alpha" or "zeta")."""
    return np.array([read_json(d / "probe.json")[probe][label] for d in seeds], dtype=np.float64)


def figure_spectrum(runs: dict[str, list[Path]], out: Path) -> plt.Figure:
    spectra = {run: read_columns(seeds[0] / "spectrum_pooled.csv", ["singular_value"])[:, 0]
               for run, seeds in runs.items()}
    return plot_spectra(spectra, out / "spectrum_pooled",
                        title=f"Singular value spectrum, pooled ({lowest_seed_note(runs)})")


def figure_dim_std(runs: dict[str, list[Path]], out: Path) -> plt.Figure:
    stds = {run: read_columns(seeds[0] / "dim_std_pooled.csv", ["std"])[:, 0] for run, seeds in runs.items()}
    return plot_stds(stds, out / "dim_std_pooled", title=f"Per-dimension std, pooled ({lowest_seed_note(runs)})")


def figure_rankme(runs: dict[str, list[Path]], out: Path) -> plt.Figure:
    d = max(int(read_json(seeds[0] / "collapse.json")["pooled"]["d"]) for seeds in runs.values())
    values = {run: {level: collapse_values(seeds, level, "rankme") for level in ("pooled", "tokens")}
              for run, seeds in runs.items()}
    title = f"Effective rank ({split_note(runs)})"
    return plot_bars({title: values}, out / "rankme", "RankMe", refs={title: {f"maximum ($d$ = {d})": d}},
                     log=True, bottom=1.0)


def figure_probe_mse(runs: dict[str, list[Path]], out: Path) -> plt.Figure:
    methods = {run: seeds for run, seeds in runs.items() if run != REFERENCE}
    floor = runs.get(REFERENCE)
    panels, refs = {}, {}
    for label, symbol in LABELS.items():
        title = f"Probe MSE on {symbol} ({split_note(methods)})"
        panels[title] = {run: {name: probe_values(seeds, probe, label) for probe, name in PROBES.items()}
                         for run, seeds in methods.items()}
        if floor is not None:
            refs[title] = {f"random init, {name}": float(probe_values(floor, probe, label).mean())
                           for probe, name in PROBES.items()}
    return plot_bars(panels, out / "probe_mse", "MSE", refs=refs)


def window_starts(path: Path) -> np.ndarray:
    """pca_val.csv -> (N,) start frame t0 of each window, the last field of its id "file:object:t0"."""
    with open(path, newline="", encoding="utf-8") as f:
        return np.array([float(row["id"].rsplit(":", 1)[1]) for row in csv.DictReader(f)], dtype=np.float64)


def figure_pca(runs: dict[str, list[Path]], out: Path) -> list[plt.Figure]:
    points = {run: read_columns(seeds[0] / "pca_val.csv", ["pc1", "pc2", "alpha", "zeta"])  # (N, 4)
              for run, seeds in runs.items()}
    starts = {run: window_starts(seeds[0] / "pca_val.csv") for run, seeds in runs.items()}  # (N,)
    shares = {run: read_json(seeds[0] / "collapse.json")["pca_pooled_variance_share"] for run, seeds in runs.items()}
    note = lowest_seed_note(runs)
    colorings = {label: (symbol, {run: p[:, column] for run, p in points.items()})
                 for column, (label, symbol) in enumerate(LABELS.items(), start=2)}
    colorings["time"] = ("start frame $t_0$", starts)
    return [plot_pca({run: (p[:, :2], values[run]) for run, p in points.items()}, out / f"pca_{name}", label,
                     shares, title=f"Pooled embeddings on their top two principal axes, colored by {label} ({note})")
            for name, (label, values) in colorings.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("report/figures"))
    ap.add_argument("--runs", nargs="+", help="run folders to plot, in this order (default: all)")
    args = ap.parse_args()

    runs = find_runs(args.results, args.runs)
    if not runs:
        ap.error(f"no results/<run>/seed<k>/probe.json under {args.results}")
    for figure in (figure_spectrum, figure_rankme, figure_dim_std, figure_probe_mse, figure_pca):
        figure(runs, args.out)
        plt.close("all")
    for run, seeds in runs.items():
        print(f"{run:<16} seeds {', '.join(d.name[4:] for d in seeds)}")
    print(f"wrote {len(list(args.out.glob('*.pdf')))} figures (PNG + PDF) to {args.out}")


if __name__ == "__main__":
    main()
