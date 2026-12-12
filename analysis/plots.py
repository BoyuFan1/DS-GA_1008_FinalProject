"""Collapse plots in one fixed style, several runs overlaid, sized for the ICML template.

Each run is an embedding matrix Z: (N, d) keyed by its run name. Every figure is
saved as PNG and PDF. Colors follow the run, not its position in the dict: the
baselines always get the same color, other runs take the next free slots, and
every line also has its own dash pattern so print and color-blind readers can
tell runs apart. The random-init encoder is the gray dotted reference floor.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.collapse import ArrayLike, per_dim_std, singular_spectrum

COLUMN_WIDTH = 3.25  # inches, one ICML column
FIGURE_HEIGHT = 2.2

# Categorical slots (light surface), validated for adjacent-pair CVD separation.
SLOTS = ("#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17")
DASHES = ("-", "--", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1)), (0, (8, 2)))
FIXED_SLOT = {"vicreg": 0, "sigreg": 1, "noreg": 2}
REFERENCE = "random_init"
REFERENCE_COLOR = "#8c8c8c"
TEXT_COLOR = "#191919"
GRID_COLOR = "#e6e6e6"

# Plotted floor for values that are exactly 0 on a log axis.
LOG_FLOOR = 1e-8

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.3,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def run_styles(names: list[str]) -> dict[str, dict]:
    """Line style (color, linestyle) of every run name, stable across figures."""
    free = [i for i in range(len(SLOTS)) if i not in FIXED_SLOT.values()]
    styles = {}
    for name in names:
        key = name.lower()
        if key == REFERENCE:
            styles[name] = {"color": REFERENCE_COLOR, "linestyle": ":"}
            continue
        if key in FIXED_SLOT:
            slot = FIXED_SLOT[key]
        elif free:
            slot = free.pop(0)
        else:
            raise ValueError(f"more than {len(SLOTS)} runs in one figure: facet them instead")
        styles[name] = {"color": SLOTS[slot], "linestyle": DASHES[slot]}
    return styles


def save(fig: plt.Figure, out: str | Path) -> list[Path]:
    """Save fig as out.png and out.pdf (any suffix on out is dropped); returns both paths."""
    out = Path(out).with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = [out.with_suffix(".png"), out.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return paths


def overlay(curves: dict[str, np.ndarray], xlabel: str, ylabel: str, title: str) -> plt.Figure:
    """curves: {run_name: (k,) values, descending} -> one log-y figure, one line per run."""
    styles = run_styles(list(curves))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, FIGURE_HEIGHT))
        for name, y in curves.items():
            x = np.arange(1, len(y) + 1)
            ax.plot(x, np.maximum(y, LOG_FLOOR), label=name, **styles[name])
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.legend(loc="best")
        fig.tight_layout()
    return fig


def plot_spectrum(runs: dict[str, ArrayLike], out: str | Path, normalize: bool = True) -> plt.Figure:
    """runs: {run_name: Z (N, d)} -> singular spectra overlaid on a log scale.

    With normalize, each spectrum is divided by its largest value, so runs with
    different embedding scales compare by shape. Exact zeros sit at LOG_FLOOR.
    """
    curves = {}
    for name, Z in runs.items():
        s = singular_spectrum(Z)
        curves[name] = s / s[0] if normalize and s[0] > 0 else s
    ylabel = r"$\sigma_k / \sigma_1$" if normalize else r"$\sigma_k$"
    fig = overlay(curves, "index $k$", ylabel, "Singular value spectrum (centered)")
    save(fig, out)
    return fig


def plot_dim_std(runs: dict[str, ArrayLike], out: str | Path) -> plt.Figure:
    """runs: {run_name: Z (N, d)} -> per-dimension std, sorted descending, overlaid."""
    curves = {name: np.sort(per_dim_std(Z))[::-1] for name, Z in runs.items()}
    fig = overlay(curves, "dimension (sorted)", "std", "Per-dimension std")
    save(fig, out)
    return fig


Curve = tuple[list[int], list[float]]   # (epochs, values)


def plot_epoch_curves(means: dict[str, Curve], probes: dict[str, dict[str, Curve]], out: str | Path,
                      labels: dict[str, str] | None = None, best: dict[str, tuple[int, float]] | None = None) -> list[Path]:
    """Model selection over training (scripts/epoch_curve.py); returns the saved paths.

    means: {run_name: (epochs, val mean of the linear and kNN MSE)} -> left panel, one line per run;
    best: {run_name: (epoch, value)} -> a star there, annotated with the value (3 decimals).
    probes: {run_name: {"linear": (epochs, MSE), "knn": (epochs, MSE)}} -> right panel; color = run,
    solid = linear, dashed = kNN. labels: {run_name: legend label}; styles stay keyed by run name.
    """
    labels, best = labels or {}, best or {}
    styles = run_styles(list(dict.fromkeys([*means, *probes])))
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(2 * COLUMN_WIDTH, FIGURE_HEIGHT + 0.8))
        for name, (x, y) in means.items():
            left.plot(x, y, marker="o", markersize=2.5, label=labels.get(name, name), **styles[name])
        for name, (epoch, value) in best.items():
            left.plot([epoch], [value], marker="*", markersize=9, color=styles[name]["color"],
                      markeredgecolor="white", markeredgewidth=0.5, linestyle="none", zorder=4)
            left.annotate(f"{value:.3f}", (epoch, value), textcoords="offset points", xytext=(0, -11),
                          ha="center", fontsize=6.5, color=TEXT_COLOR, zorder=5)
        left.set_title("Mean of linear and kNN (star: best epoch)", loc="left")
        for name, curves in probes.items():
            for probe, dash in (("linear", "-"), ("knn", "--")):
                x, y = curves[probe]
                right.plot(x, y, marker="o", markersize=2.5, color=styles[name]["color"], linestyle=dash,
                           label=f"{labels.get(name, name)} {'kNN' if probe == 'knn' else probe}")
        right.set_title("Val MSE per probe", loc="left")
        epochs = sorted({e for x, _ in means.values() for e in x})
        for ax in (left, right):
            ax.set_xticks(epochs)
            ax.set_xlabel("epoch")
            ax.set_ylabel("val MSE (lower is better)")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
        left.margins(y=0.15)
        fig.tight_layout()
    paths = save(fig, out)
    plt.close(fig)
    return paths
