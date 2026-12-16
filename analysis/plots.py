"""Collapse and probe plots in one fixed style, several runs per figure, sized for the ICML template.

A run is keyed by its run name; the plot_* functions take either an embedding
matrix Z: (N, d) per run (plot_spectrum, plot_dim_std) or values computed from it
(plot_spectra, plot_stds, plot_bars, plot_pca), e.g. the plot-ready files in
results/. Every figure is saved as PNG and PDF. Colors follow the run, not its
position in the dict: the baselines always get the same color, other runs take
the next free slots, and every line also has its own dash pattern so print and
color-blind readers can tell runs apart. The random-init encoder is the gray
dotted reference floor. A run "<method>-ep<k>" (the encoder after k epochs) takes its
method's color and is labelled "<Method> (ep k)".
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from analysis.collapse import ArrayLike, per_dim_std, singular_spectrum

COLUMN_WIDTH = 3.25  # inches, one ICML column
TEXT_WIDTH = 6.75  # inches, both ICML columns
FIGURE_HEIGHT = 2.2
BAR_PANEL_HEIGHT = 1.45  # inches per stacked bar panel
PCA_HEIGHT = 1.55
LEGEND_HEIGHT = 0.3  # inches above the axes for a two-row legend
ROTATE_TICKS_ABOVE = 5  # bar charts with more runs than this slant their run names

# One color per method in every figure. Categorical slots (light surface), from the reference palette: the four
# baselines keep figures-report's colors; other runs take the free slots (green, yellow). Each slot has its own
# dash pattern and bars carry their run's name, since not every pair of hues is far apart for every reader.
SLOTS = ("#257de0", "#f47230", "#00b894", "#6a4ce2", "#008a17", "#f2a600")
DASHES = ("-", "--", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (8, 2)), (0, (3, 1, 1, 1)))
FIXED_SLOT = {"vicreg": 0, "sigreg": 1, "noreg": 2, "svreg": 3}
# Our criterion: a color no baseline uses, and a lighter shade of it for a second epoch of the same run in one
# figure (the earlier epoch takes the main color: "Ours (ep 6)" crimson, "Ours (ep 15)" light). Each shade
# passes the CVD and normal-vision checks against each baseline color and against the other shade.
OURS = "pooledvc-s4"
OURS_SHADES = (("#c2185b", "-"), ("#e994c8", (0, (4, 1.5))))
REFERENCE = "random_init"
REFERENCE_COLOR = "#8c8c8c"
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#5c5c5c"
GRID_COLOR = "#e6e6e6"
DISPLAY_NAMES = {"vicreg": "VICReg", "sigreg": "SIGReg", "noreg": "No reg.", "svreg": "SVReg",
                 "random_init": "Random init", "pooledvc-s4": "Ours (ep 15)", "pooledvc-s4-ep6": "Ours (ep 6)",
                 "vicreg-ep8": "VICReg (ep 8)"}
EPOCH_SUFFIX = re.compile(r"(.+)-ep(\d+)")

# Bars: series inside a group differ by texture (solid, then 45 and 135 degree hatches over a light
# wash of the run's color); touching bars are separated by a thin surface-colored gap.
HATCHES = ("", "////", "\\\\\\\\")
WASH_ALPHA = 0.12
BAR_GAP = 0.6  # points
REF_DASHES = ((0, (5, 3)), (0, (1.5, 1.5)), (0, (5, 1.5, 1.5, 1.5)))

# Points colored by an ordered label: viridis (perceptually uniform, readable with color-vision
# deficiencies), its hue change keeping up to 9 levels apart. Low values take the green end, high the
# dark purple one; the yellow end is cut off (1.3:1 contrast on white), so the light end clears 2:1.
LABEL_CMAP = "viridis"
LABEL_CMAP_RANGE = (0.75, 0.0)  # (lowest value, highest value) as positions on LABEL_CMAP
MAX_DISCRETE_LEVELS = 12  # more distinct values than this get a continuous colorbar
DRAW_ORDER_SEED = 0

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
    "hatch.linewidth": 0.6,
    "pdf.fonttype": 42,
}


def epoch_of(name: str) -> float:
    """Run name -> the epoch in its "-ep<k>" suffix; a run without one is the final encoder (inf)."""
    match = EPOCH_SUFFIX.fullmatch(name.lower())
    return int(match[2]) if match else float("inf")


def run_styles(names: list[str]) -> dict[str, dict]:
    """Line style (color, linestyle) of every run name, stable across figures: a method's color everywhere."""
    free = [i for i in range(len(SLOTS)) if i not in FIXED_SLOT.values()]
    ours = sorted((n for n in names if method_of(n) == OURS), key=epoch_of)
    if len(ours) > len(OURS_SHADES):
        raise ValueError(f"more than {len(OURS_SHADES)} runs of {OURS} in one figure")
    styles, used = {}, set()
    for name in names:
        key = method_of(name)
        if key == REFERENCE:
            styles[name] = {"color": REFERENCE_COLOR, "linestyle": ":"}
            continue
        if key == OURS:
            color, dash = OURS_SHADES[ours.index(name)]
            styles[name] = {"color": color, "linestyle": dash}
            continue
        if key in FIXED_SLOT and FIXED_SLOT[key] not in used:  # a second epoch of the same method: next free slot
            slot = FIXED_SLOT[key]
        elif free:
            slot = free.pop(0)
        else:
            raise ValueError("more runs than colors in one figure: facet them instead")
        used.add(slot)
        styles[name] = {"color": SLOTS[slot], "linestyle": DASHES[slot]}
    return styles


def method_of(name: str) -> str:
    """Run name -> its method, without an "-ep<k>" epoch suffix (vicreg-ep8 -> vicreg)."""
    match = EPOCH_SUFFIX.fullmatch(name.lower())
    return match[1] if match else name.lower()


def display_name(name: str) -> str:
    """Run name -> its label in figures: DISPLAY_NAMES, else "<Method> (ep k)" for "<method>-ep<k>" when the
    method has a display name, else the name unchanged."""
    key = name.lower()
    if key in DISPLAY_NAMES:
        return DISPLAY_NAMES[key]
    match = EPOCH_SUFFIX.fullmatch(key)
    if match and match[1] in DISPLAY_NAMES:
        return f"{DISPLAY_NAMES[match[1]]} (ep {match[2]})"
    return name


def save(fig: plt.Figure, out: str | Path) -> list[Path]:
    """Save fig as out.png and out.pdf (any suffix on out is dropped); returns both paths."""
    out = Path(out).with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = [out.with_suffix(".png"), out.with_suffix(".pdf")]
    for path in paths:
        metadata = {"CreationDate": None} if path.suffix == ".pdf" else None  # same bytes on every run
        fig.savefig(path, dpi=300, bbox_inches="tight", metadata=metadata)
    return paths


def overlay(curves: dict[str, np.ndarray], xlabel: str, ylabel: str, title: str) -> plt.Figure:
    """curves: {run_name: (k,) values, descending} -> one log-y figure, one line per run."""
    styles = run_styles(list(curves))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, FIGURE_HEIGHT + LEGEND_HEIGHT))
        for name, y in curves.items():
            x = np.arange(1, len(y) + 1)
            ax.plot(x, np.maximum(y, LOG_FLOOR), label=display_name(name), **styles[name])
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        top_legend(fig, ax.get_legend_handles_labels()[0], ncol=3)
    return fig


def top_legend(fig: plt.Figure, handles: list, ncol: int) -> None:
    """Legend centered above the axes (never on the data), then the layout below it (LEGEND_HEIGHT per two rows)."""
    fig.legend(handles=handles, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1.0))
    rows = -(-len(handles) // ncol)
    fig.tight_layout(rect=(0, 0, 1, 1 - LEGEND_HEIGHT * max(2, rows) / 2 / fig.get_figheight()))


def plot_spectra(spectra: dict[str, ArrayLike], out: str | Path, normalize: bool = True,
                 title: str = "Singular value spectrum (centered)") -> plt.Figure:
    """spectra: {run_name: (k,) singular values, descending} -> overlaid on a log scale.

    With normalize, each spectrum is divided by its largest value, so runs with
    different embedding scales compare by shape. Exact zeros sit at LOG_FLOOR.
    """
    curves = {}
    for name, s in spectra.items():
        s = np.asarray(s, dtype=np.float64)
        curves[name] = s / s[0] if normalize and s[0] > 0 else s
    ylabel = r"$\sigma_k / \sigma_1$" if normalize else r"$\sigma_k$"
    fig = overlay(curves, "index $k$", ylabel, title)
    save(fig, out)
    return fig


def plot_spectrum(runs: dict[str, ArrayLike], out: str | Path, normalize: bool = True) -> plt.Figure:
    """runs: {run_name: Z (N, d)} -> singular spectra of the centered Z, overlaid (see plot_spectra)."""
    return plot_spectra({name: singular_spectrum(Z) for name, Z in runs.items()}, out, normalize)


def plot_stds(stds: dict[str, ArrayLike], out: str | Path, title: str = "Per-dimension std") -> plt.Figure:
    """stds: {run_name: (d,) per-dimension std} -> sorted descending, overlaid on a log scale."""
    curves = {name: np.sort(np.asarray(s, dtype=np.float64))[::-1] for name, s in stds.items()}
    fig = overlay(curves, "dimension (sorted)", "std", title)
    save(fig, out)
    return fig


def plot_dim_std(runs: dict[str, ArrayLike], out: str | Path) -> plt.Figure:
    """runs: {run_name: Z (N, d)} -> per-dimension std, sorted descending, overlaid (see plot_stds)."""
    return plot_stds({name: per_dim_std(Z) for name, Z in runs.items()}, out)


def draw_bar(ax: plt.Axes, x: float, width: float, values: np.ndarray, color: str, hatch: str,
             bottom: float) -> None:
    """values: (n_seeds,) -> one bar at x from bottom to the mean; with >= 2 seeds, the sample std
    (ddof=1) as an error bar and one dot per seed."""
    mean = float(values.mean())
    style = {"edgecolor": "white", "linewidth": BAR_GAP}
    if hatch:
        style |= {"facecolor": to_rgba(color, WASH_ALPHA), "hatch": hatch, "hatchcolor": color}
    else:
        style |= {"facecolor": color}
    ax.bar(x, mean - bottom, width, bottom=bottom, **style)
    if len(values) >= 2:
        ax.errorbar(x, mean, yerr=values.std(ddof=1), color=TEXT_COLOR, linewidth=0.7, capsize=1.5,
                    capthick=0.7)
        ax.scatter(np.full(len(values), x), values, s=5, color=TEXT_COLOR, edgecolors="white",
                   linewidths=0.4, zorder=3)


def plot_bars(panels: dict[str, dict[str, dict[str, ArrayLike]]], out: str | Path, ylabel: str,
              refs: dict[str, dict[str, float]] | None = None, log: bool = False,
              bottom: float = 0.0) -> plt.Figure:
    """panels: {panel_title: {run_name: {series: (n_seeds,) values}}} -> one bar group per run.

    Panels are stacked and share the x axis (run names as tick labels). The run's color carries
    identity; the series inside a group differ by texture (first solid, then hatched), named in a
    neutral legend. Bar height is the mean over seeds (see draw_bar for the spread). refs:
    {panel_title: {name: y}} adds dashed reference lines in the reference gray, in the legend by
    name and with their value at the right edge. log uses a base-2 axis; bars start at bottom
    (use the smallest possible value, e.g. 1 for RankMe, on a log axis).
    """
    names = list(dict.fromkeys(n for runs in panels.values() for n in runs))
    series = list(dict.fromkeys(s for runs in panels.values() for r in runs.values() for s in r))
    ref_names = list(dict.fromkeys(k for r in (refs or {}).values() for k in r))
    if len(series) > len(HATCHES) or len(ref_names) > len(REF_DASHES):
        raise ValueError(f"at most {len(HATCHES)} series and {len(REF_DASHES)} reference lines")
    styles = run_styles(names)
    width = 0.8 / len(series)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(panels), 1, figsize=(COLUMN_WIDTH, BAR_PANEL_HEIGHT * len(panels) + LEGEND_HEIGHT),
                                 sharex=True, squeeze=False)
        for ax, (title, runs) in zip(axes[:, 0], panels.items()):
            ax.set_axisbelow(True)
            for i, name in enumerate(names):
                for j, s in enumerate(series):
                    values = np.asarray(runs.get(name, {}).get(s, []), dtype=np.float64)
                    if values.size:
                        x = i + (j - (len(series) - 1) / 2) * width
                        draw_bar(ax, x, width, values, styles[name]["color"], HATCHES[j], bottom)
            panel_refs = sorted((refs or {}).get(title, {}).items(), key=lambda item: item[1])
            last = len(panel_refs) - 1
            for k, (ref, y) in enumerate(panel_refs):
                # Lowest value label under its line, highest above, so two close lines never collide.
                va = "center" if last == 0 or 0 < k < last else "top" if k == 0 else "bottom"
                ax.axhline(y, color=SECONDARY_TEXT_COLOR, linewidth=0.9,
                           linestyle=REF_DASHES[ref_names.index(ref)], zorder=2.5)
                ax.annotate(f"{y:.3g}", xy=(1, y), xycoords=("axes fraction", "data"), xytext=(2, 0),
                            textcoords="offset points", ha="left", va=va, fontsize=6,
                            color=SECONDARY_TEXT_COLOR)
            if log:
                ax.set_yscale("log", base=2)
                ax.yaxis.set_major_locator(LogLocator(base=2, numticks=12))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.set_ylim(bottom=bottom)
            ax.grid(axis="x", visible=False)
            ax.set_title(title, loc="left")
            ax.set_ylabel(ylabel)
        if len(names) > ROTATE_TICKS_ABOVE:  # one line each, slanted, so long names do not collide
            axes[-1, 0].set_xticks(range(len(names)), [display_name(n) for n in names], rotation=30, ha="right",
                                   rotation_mode="anchor")
        else:
            axes[-1, 0].set_xticks(range(len(names)), [tick_label(n) for n in names])
        handles = [Patch(facecolor=to_rgba(REFERENCE_COLOR, WASH_ALPHA) if HATCHES[j] else REFERENCE_COLOR,
                         edgecolor="white", hatch=HATCHES[j], hatchcolor=REFERENCE_COLOR, label=s)
                   for j, s in enumerate(series)]
        handles += [Line2D([], [], color=SECONDARY_TEXT_COLOR, linewidth=0.9, linestyle=REF_DASHES[k], label=r)
                    for k, r in enumerate(ref_names)]
        top_legend(fig, handles, ncol=2)
    save(fig, out)
    return fig


def tick_label(name: str) -> str:
    """Run name -> display name, on two lines when it is long enough to collide with its neighbors."""
    label = display_name(name)
    return label.replace(" ", "\n", 1) if len(label) > 8 else label


def label_colors(k: int) -> list[tuple]:
    """k ordered levels -> k RGBA colors sampled evenly over LABEL_CMAP_RANGE, low to high."""
    cmap = plt.get_cmap(LABEL_CMAP)
    return [cmap(t) for t in np.linspace(*LABEL_CMAP_RANGE, k)]


def percent(share: float) -> str:
    """Variance share -> percent label that stays informative near 0 and 1 (0.06%, 99.9%)."""
    if share < 0.01:
        return f"{share:.2%}"
    return f"{share:.1%}" if share > 0.99 else f"{share:.0%}"


def plot_pca(runs: dict[str, tuple[ArrayLike, ArrayLike]], out: str | Path, label: str,
             shares: dict[str, ArrayLike] | None = None, title: str | None = None) -> plt.Figure:
    """runs: {run_name: (coords (N, 2), values (N,))} -> one scatter panel per run, colored by value.

    Up to MAX_DISCRETE_LEVELS distinct values (pooled over runs) each get one color of label_colors,
    named on a discrete colorbar; more values (e.g. time) get a continuous colorbar over the same
    colors. Points are drawn in a fixed random order so no level hides another. Both axes of a panel
    share one scale, so a direction with little variance shows as a flat cloud; panels have no ticks:
    they compare the shape of each embedding, not its scale (plot_stds shows scale).
    shares: {run_name: (2,) variance share of PC1 and PC2}, shown in the axis labels. title goes
    above the panels, on the left.
    """
    levels = np.unique(np.concatenate([np.asarray(v, dtype=np.float64) for _, v in runs.values()]))
    discrete = len(levels) <= MAX_DISCRETE_LEVELS
    cmap = ListedColormap(label_colors(len(levels) if discrete else 256))
    norm = Normalize(-0.5, len(levels) - 0.5) if discrete else Normalize(levels[0], levels[-1])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(runs), figsize=(TEXT_WIDTH, PCA_HEIGHT), squeeze=False,
                                 layout="constrained")
        for ax, (name, (coords, values)) in zip(axes[0], runs.items()):
            coords = np.asarray(coords, dtype=np.float64)  # (N, 2)
            values = np.asarray(values, dtype=np.float64)  # (N,)
            color = np.searchsorted(levels, values) if discrete else values
            order = np.random.default_rng(DRAW_ORDER_SEED).permutation(len(coords))
            points = ax.scatter(coords[order, 0], coords[order, 1], c=color[order], cmap=cmap, norm=norm,
                                s=2, linewidths=0, rasterized=True)
            share = None if shares is None else shares.get(name)
            ax.set_xlabel("PC1" if share is None else f"PC1 ({percent(share[0])})")
            ax.set_ylabel("PC2" if share is None else f"PC2 ({percent(share[1])})")
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_title(display_name(name), loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        bar = fig.colorbar(points, ax=axes[0], fraction=0.03, pad=0.01, aspect=15)
        if discrete:
            bar.set_ticks(range(len(levels)), labels=[f"{v:g}" for v in levels])
        bar.set_label(label)
        bar.outline.set_linewidth(0)
        if title:
            fig.suptitle(title, x=0.0, ha="left", fontsize=STYLE["axes.titlesize"])
    save(fig, out)
    return fig


Curve = tuple[list[int], list[float]]   # (epochs, values)
SLIDE_STYLE = {**STYLE, "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "legend.fontsize": 11,
               "xtick.labelsize": 11, "ytick.labelsize": 11, "lines.linewidth": 2.0}
SLIDE_SIZE = (6.4, 4.2)   # inches


def label_above(name: str, epoch: int, value: float, means: dict[str, Curve],
                best: dict[str, tuple[int, float]]) -> bool:
    """Whether a best-epoch star's value label goes above it (default: below).

    Of several stars at one epoch only the lowest keeps its label below; a lone star's label goes to the
    side with more room to the other runs' curves at that epoch.
    """
    if any(e == epoch and v < value for other, (e, v) in best.items() if other != name):
        return True
    others = [float(np.interp(epoch, x, y)) for other, (x, y) in means.items() if other != name and x[0] <= epoch <= x[-1]]
    room_below = min((value - v for v in others if v <= value), default=np.inf)
    room_above = min((v - value for v in others if v > value), default=np.inf)
    return room_above > room_below


def draw_mean_curves(ax: plt.Axes, means: dict[str, Curve], styles: dict[str, dict], labels: dict[str, str],
                     best: dict[str, tuple[int, float]], marker: float, star: float, note: float) -> None:
    """One line per run of its val mean over epochs; a star at each run's best epoch, annotated (3 decimals)."""
    for name, (x, y) in means.items():
        ax.plot(x, y, marker="o", markersize=marker, label=labels.get(name, name), **styles[name])
    for name, (epoch, value) in best.items():
        ax.plot([epoch], [value], marker="*", markersize=star, color=styles[name]["color"],
                markeredgecolor="white", markeredgewidth=0.5, linestyle="none", zorder=4)
        above = label_above(name, epoch, value, means, best)
        ax.annotate(f"{value:.3f}", (epoch, value), textcoords="offset points",
                    xytext=(0, 0.55 * star if above else -1.7 * note), va="bottom" if above else "baseline",
                    ha="center", fontsize=note, color=TEXT_COLOR, zorder=2.4,  # below the spines (2.5)
                    bbox={"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    ax.set_xticks(sorted({e for x, _ in means.values() for e in x}))
    ax.set_xlabel("epoch")
    ax.set_ylabel("val MSE (lower is better)")
    ax.margins(y=0.2)


def plot_epoch_curve_slides(means: dict[str, Curve], out: str | Path, labels: dict[str, str] | None = None,
                            best: dict[str, tuple[int, float]] | None = None,
                            title: str = "Val MSE, mean of linear and kNN probes (star: best epoch)",
                            ncol: int = 3) -> list[Path]:
    """Slide version of plot_epoch_curves' left panel: val mean vs epoch per run, best-epoch stars, legend below
    in `ncol` columns."""
    labels, best = labels or {}, best or {}
    styles = run_styles(list(means))
    with plt.rc_context(SLIDE_STYLE):
        fig, ax = plt.subplots(figsize=SLIDE_SIZE)
        draw_mean_curves(ax, means, styles, labels, best, marker=4, star=16, note=10)
        ax.set_title(title, loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=ncol)
        fig.tight_layout()
    paths = save(fig, out)
    plt.close(fig)
    return paths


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
        draw_mean_curves(left, means, styles, labels, best, marker=2.5, star=9, note=6.5)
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


SHARE_LINES = (0.005, 0.01, 0.1)    # constant between-window shares drawn by plot_variance_split
SPLIT_PAD = 0.4                     # decades of margin around the data in plot_variance_split
ZOOM_PAD = 0.25                     # decades of margin around the zoomed points
SHARE_DASH = (0, (4, 3))
SHARE_LABEL_SPAN = 0.35             # decades along a share line taken by its label
Limits = tuple[float, float]        # (low, high) as log10


def padded(values: np.ndarray, pad: float) -> Limits:
    """values: (n,) positive -> their log10 range widened by pad decades on both sides."""
    logs = np.log10(values)
    return float(logs.min() - pad), float(logs.max() + pad)


def draw_share_lines(ax: plt.Axes, shares: tuple[float, ...], xlim: Limits, ylim: Limits,
                     points: np.ndarray) -> None:
    """Dashed lines of constant between share s (between = within * s / (1 - s)), each labeled with s at the
    place along its visible part farthest from points: (n, 2) log10 (within, between) of the plotted markers.
    The label of the lowest line sits below it, the others above."""
    for share in shares:
        lift = np.log10(share / (1 - share))
        x = np.logspace(xlim[0], xlim[1], 2)
        ax.plot(x, x * 10 ** lift, color=SECONDARY_TEXT_COLOR, linestyle=SHARE_DASH, linewidth=0.6, zorder=1)
        enter, leave = max(xlim[0], ylim[0] - lift), min(xlim[1], ylim[1] - lift)
        if leave - enter < SHARE_LABEL_SPAN:
            continue
        below = share == min(shares)
        side = -0.5 * SHARE_LABEL_SPAN if below else 0.5 * SHARE_LABEL_SPAN   # label center off the line, decades
        starts = np.linspace(enter + 0.05 * (leave - enter), leave - SHARE_LABEL_SPAN, 40)
        clearance = [min_distance(points, [(s + f * SHARE_LABEL_SPAN - side / 2, s + f * SHARE_LABEL_SPAN + lift + side / 2)
                                           for f in (0.0, 0.5, 1.0)]) for s in starts]
        at = starts[int(np.argmax(clearance))]
        ax.annotate(f"{share * 100:g}%", (10 ** at, 10 ** (at + lift)), textcoords="offset points",
                    xytext=(1.5, -1.5) if below else (-1.5, 1.5), rotation=45, rotation_mode="anchor",
                    ha="left", va="top" if below else "bottom", fontsize=6.5, color=SECONDARY_TEXT_COLOR, zorder=2)


def min_distance(points: np.ndarray, probes: list[tuple[float, float]]) -> float:
    """points: (n, 2), probes: k (x, y) -> smallest distance between a probe and a point (inf without points)."""
    if len(points) == 0:
        return float("inf")
    return float(np.min(np.linalg.norm(points[None, :, :] - np.array(probes)[:, None, :], axis=2)))


def draw_variance_split(ax: plt.Axes, paths: dict[str, tuple[np.ndarray, np.ndarray]], styles: dict[str, dict],
                        labels: dict[str, str], best: dict[str, tuple[float, float]],
                        reference: tuple[float, float] | None, shares: tuple[float, ...],
                        xlim: Limits, ylim: Limits, scale: float = 1.0) -> None:
    """One panel of plot_variance_split on log-log axes with equal decades, limited to xlim, ylim (log10);
    scale multiplies the marker sizes."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    markers = [np.column_stack(wb) for wb in paths.values()] + [np.array([p]) for p in best.values()]
    markers += [np.array([reference])] if reference is not None else []
    logs = np.log10(np.concatenate(markers))
    inside = (logs[:, 0] >= xlim[0]) & (logs[:, 0] <= xlim[1]) & (logs[:, 1] >= ylim[0]) & (logs[:, 1] <= ylim[1])
    draw_share_lines(ax, shares, xlim, ylim, logs[inside])
    for name, (w, b) in paths.items():
        style = styles[name]
        ax.plot(w, b, marker="o", markersize=2.5 * scale, label=labels.get(name, display_name(name)), **style)
        ax.plot(w[0], b[0], marker="o", markersize=4.5 * scale, markerfacecolor="white", markeredgecolor=style["color"],
                markeredgewidth=0.8, linestyle="none", zorder=3)
        if name in best:
            ax.plot(*best[name], marker="*", markersize=10 * scale, color=style["color"], markeredgecolor="white",
                    markeredgewidth=0.5, linestyle="none", zorder=4)
    if reference is not None:
        ax.plot(*reference, marker="o", markersize=5 * scale, color=REFERENCE_COLOR, linestyle="none",
                label=display_name(REFERENCE), zorder=3)
    ax.set_xlim(10 ** xlim[0], 10 ** xlim[1])
    ax.set_ylim(10 ** ylim[0], 10 ** ylim[1])
    ax.set_aspect("equal")
    for axis, (low, high) in ((ax.xaxis, xlim), (ax.yaxis, ylim)):
        few = high - low < 3   # a zoom spanning few decades also gets 2x and 5x ticks, written plainly
        axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0) if few else (1.0,), numticks=20))
        if few:
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("within-window variance (sum over dims)")


def plot_variance_split(paths: dict[str, tuple[ArrayLike, ArrayLike]], out: str | Path,
                        labels: dict[str, str] | None = None, best: dict[str, tuple[float, float]] | None = None,
                        reference: tuple[float, float] | None = None, zoom: list[str] | None = None,
                        shares: tuple[float, ...] = SHARE_LINES) -> list[Path]:
    """Law of total variance of the tokens: within- vs between-window variance, log-log; returns the saved paths.

    paths: {run_name: (within, between)}, each (E,) summed over the dims (collapse.variance_split), in epoch
    order -> one line per run, an open circle at its first epoch; best: {run_name: (within, between)} -> a star;
    reference: (within, between) of the random init -> a gray point. Dashed: constant between share s, i.e.
    between = within * s / (1 - s), at 45 degrees (equal decades on both axes). zoom: runs whose best points
    (with the reference) set the limits of a second, zoomed panel, outlined in the first. labels: {run_name: label}.
    """
    labels, best = labels or {}, best or {}
    styles = run_styles(list(paths))
    paths = {name: (np.asarray(w, dtype=float), np.asarray(b, dtype=float)) for name, (w, b) in paths.items()}
    extra = [reference] if reference is not None else []
    xs = np.concatenate([w for w, _ in paths.values()] + [np.array([p[0]]) for p in extra])
    ys = np.concatenate([b for _, b in paths.values()] + [np.array([p[1]]) for p in extra])
    panels = [(padded(xs, SPLIT_PAD), padded(ys, SPLIT_PAD), "all epochs")]
    if zoom:
        focus = np.array([best[name] for name in zoom] + extra)
        panels.append((padded(focus[:, 0], ZOOM_PAD), padded(focus[:, 1], ZOOM_PAD), "zoom"))
    spans = [(x[1] - x[0], y[1] - y[0]) for x, y, _ in panels]
    height = 3.4
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), squeeze=False, figsize=(TEXT_WIDTH if zoom else COLUMN_WIDTH, height),
                                 gridspec_kw={"width_ratios": [dx / dy for dx, dy in spans]})
        for ax, (xlim, ylim, title) in zip(axes[0], panels):
            draw_variance_split(ax, paths, styles, labels, best, reference, shares, xlim, ylim)
            ax.set_title(f"Variance split of the tokens, val ({title})", loc="left")
        axes[0][0].set_ylabel("between-window variance (sum over dims)")
        if zoom:
            (x0, x1), (y0, y1), _ = panels[1]
            axes[0][0].add_patch(plt.Rectangle((10 ** x0, 10 ** y0), 10 ** x1 - 10 ** x0, 10 ** y1 - 10 ** y0,
                                               fill=False, edgecolor=SECONDARY_TEXT_COLOR, linewidth=0.6, zorder=5))
        handles = axes[0][0].get_legend_handles_labels()[0]
        handles += [Line2D([], [], marker="o", markersize=4.5, markerfacecolor="white", markeredgecolor=TEXT_COLOR,
                           linestyle="none", label="first epoch (2)"),
                    Line2D([], [], marker="*", markersize=8, color=TEXT_COLOR, linestyle="none", label="best epoch"),
                    Line2D([], [], color=SECONDARY_TEXT_COLOR, linestyle=SHARE_DASH, linewidth=0.6,
                           label="constant between share")]
        top_legend(fig, handles, ncol=5 if zoom else 3)
    paths_out = save(fig, out)
    plt.close(fig)
    return paths_out


SLIDE_SHARES = (0.01, 0.1)
SLIDE_MARKER_SCALE = 1.4


def plot_variance_split_slides(paths: dict[str, tuple[ArrayLike, ArrayLike]], out: str | Path,
                               labels: dict[str, str] | None = None,
                               best: dict[str, tuple[float, float]] | None = None,
                               reference: tuple[float, float] | None = None,
                               shares: tuple[float, ...] = SLIDE_SHARES) -> list[Path]:
    """Slide version of plot_variance_split: one panel around every plotted point (squared up so the share lines
    stay at 45 degrees), slide fonts, legend on the right; same inputs, returns the saved paths."""
    labels, best = labels or {}, best or {}
    styles = run_styles(list(paths))
    paths = {name: (np.asarray(w, dtype=float), np.asarray(b, dtype=float)) for name, (w, b) in paths.items()}
    extra = [reference] if reference is not None else []
    xlim = padded(np.concatenate([w for w, _ in paths.values()] + [np.array([p[0]]) for p in extra]), ZOOM_PAD)
    ylim = padded(np.concatenate([b for _, b in paths.values()] + [np.array([p[1]]) for p in extra]), ZOOM_PAD)
    grow = max(0.0, (ylim[1] - ylim[0]) - (xlim[1] - xlim[0])) / 2   # square: widen the narrower range
    xlim = (xlim[0] - grow, xlim[1] + grow)
    with plt.rc_context(SLIDE_STYLE):
        fig, ax = plt.subplots(figsize=SLIDE_SIZE)
        draw_variance_split(ax, paths, styles, labels, best, reference, shares, xlim, ylim, scale=SLIDE_MARKER_SCALE)
        for text in ax.texts:
            text.set_fontsize(10)
        ax.set_title("Between-window vs within-window variance (val)", loc="left")
        ax.set_xlabel("within-window variance")
        ax.set_ylabel("between-window variance")
        handles = ax.get_legend_handles_labels()[0]
        handles += [Line2D([], [], marker="o", markersize=4.5 * SLIDE_MARKER_SCALE, markerfacecolor="white",
                           markeredgecolor=TEXT_COLOR, linestyle="none", label="epoch 2"),
                    Line2D([], [], marker="*", markersize=10 * SLIDE_MARKER_SCALE, color=TEXT_COLOR, linestyle="none", label="best epoch"),
                    Line2D([], [], color=SECONDARY_TEXT_COLOR, linestyle=SHARE_DASH, linewidth=0.8,
                           label="constant between share")]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.04, 0.5))
        fig.tight_layout()
    paths_out = save(fig, out)
    plt.close(fig)
    return paths_out


TREE_PARTS = ("combo", "traj", "window")   # order of the stacked segments, bottom to top
TREE_LABELS = {"combo": "between parameter combinations", "traj": "between trajectories, same parameters",
               "window": "between windows of one trajectory"}


def plot_variance_tree_methods(shares: dict[str, dict[str, float]], out: str | Path, title: str) -> list[Path]:
    """shares: {run_name: {"combo", "traj", "window": share}} (summing to 1) -> one stacked bar per run in its
    color, the parts told apart by texture (TREE_PARTS order: solid, then the two hatches), the combination
    share printed on each bar; returns the saved paths."""
    names = list(shares)
    styles = run_styles(names)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, FIGURE_HEIGHT + LEGEND_HEIGHT))
        for x, name in enumerate(names):
            bottom = 0.0
            for part, hatch in zip(TREE_PARTS, HATCHES):
                value = shares[name][part]
                draw_bar(ax, x, 0.7, np.array([bottom + value]), styles[name]["color"], hatch, bottom)
                bottom += value
            combo = shares[name]["combo"]
            ax.annotate(percent(combo), (x, combo), textcoords="offset points", xytext=(0, 1.5), ha="center",
                        va="bottom", fontsize=6.5, color=TEXT_COLOR,
                        bbox={"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        ax.set_xticks(range(len(names)), [tick_label(n) for n in names],
                      rotation=30 if len(names) > ROTATE_TICKS_ABOVE else 0, ha="right" if len(names) > ROTATE_TICKS_ABOVE else "center")
        ax.set_ylim(0, 1)
        ax.set_ylabel("share of the sum of squares")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        handles = [Patch(facecolor=to_rgba(SECONDARY_TEXT_COLOR, WASH_ALPHA) if h else SECONDARY_TEXT_COLOR,
                         hatch=h, edgecolor=SECONDARY_TEXT_COLOR if h else "white", label=TREE_LABELS[p])
                   for p, h in zip(TREE_PARTS, HATCHES)]
        top_legend(fig, handles, ncol=1)
    paths = save(fig, out)
    plt.close(fig)
    return paths


def draw_seed_band(ax: plt.Axes, seeds: dict[int, Curve], style: dict, label: str, marker: str = "o") -> None:
    """seeds: {seed: (epochs, values)} on one epoch grid -> mean line over seeds, with >= 2 seeds a +- 1 sample std
    (ddof=1) band and one thin line per seed."""
    epochs = sorted(set.intersection(*(set(x) for x, _ in seeds.values())))
    values = np.array([[dict(zip(x, y))[e] for e in epochs] for x, y in seeds.values()])   # (n_seeds, n_epochs)
    mean = values.mean(axis=0)
    ax.plot(epochs, mean, marker=marker, markersize=2.5, label=f"{label} (n={len(values)})", **style)
    if len(values) >= 2:
        std = values.std(axis=0, ddof=1)
        ax.fill_between(epochs, mean - std, mean + std, color=style["color"], alpha=0.15, linewidth=0)
        for row in values:
            ax.plot(epochs, row, color=style["color"], linewidth=0.5, alpha=0.45)


def plot_variance_tree_epochs(combo: dict[str, dict[int, Curve]], knn: dict[str, dict[int, Curve]], out: str | Path,
                              labels: dict[str, str] | None = None) -> list[Path]:
    """combo, knn: {run_name: {seed: (epochs, values)}} -> two panels over epochs, top the standardized combination
    share of the train embeddings, bottom the val kNN MSE; per run the mean over seeds, a +- std band and thin
    per-seed lines; returns the saved paths."""
    labels = labels or {}
    styles = run_styles(list(dict.fromkeys([*combo, *knn])))
    with plt.rc_context(STYLE):
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 2 * FIGURE_HEIGHT), sharex=True)
        for panel, data in ((top, combo), (bottom, knn)):
            for name, seeds in data.items():
                draw_seed_band(panel, seeds, styles[name], labels.get(name, display_name(name)))
        top.set_ylabel("combination share (standardized)")
        top.set_title("Label-relevant share of the train embeddings", loc="left")
        bottom.set_ylabel("val kNN MSE (lower is better)")
        bottom.set_title("Val kNN probe", loc="left")
        bottom.set_xlabel("epoch")
        bottom.set_xticks(sorted({e for seeds in combo.values() for x, _ in seeds.values() for e in x}))
        top.legend(loc="best")
        fig.tight_layout()
    paths = save(fig, out)
    plt.close(fig)
    return paths


ERROR_CMAP = "magma_r"        # sequential, light = low error, dark = high; readable in grayscale
EMPTY_CELL = "#f2f2f2"        # combinations without a window in the split


def plot_error_grids(rows: dict[str, dict[str, np.ndarray]], row_values: tuple, col_values: tuple, out: str | Path,
                     title: str) -> list[Path]:
    """rows: {row title: {panel title: (len(row_values), len(col_values)) MSE, NaN = no data}} -> one heatmap per
    panel, every panel on one shared color scale (0 to the largest value), empty cells light gray; rows of panels
    are labelled by their row title. returns the saved paths."""
    n_rows, n_cols = len(rows), max(len(p) for p in rows.values())
    vmax = max(np.nanmax(g) for panels in rows.values() for g in panels.values())
    norm = Normalize(0.0, vmax)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(TEXT_WIDTH, 1.25 * n_rows + 0.6), squeeze=False)
        for r, (row_title, panels) in enumerate(rows.items()):
            for c, (panel_title, g) in enumerate(panels.items()):
                ax = axes[r, c]
                ax.set_facecolor(EMPTY_CELL)
                image = ax.imshow(np.ma.masked_invalid(g), cmap=ERROR_CMAP, norm=norm, aspect="auto")
                ax.set_xticks(range(len(col_values)), [f"{v:g}" for v in col_values], fontsize=5.5)
                ax.set_yticks(range(len(row_values)), [f"{v:g}" for v in row_values], fontsize=5.5)
                ax.grid(False)
                ax.set_title(f"{panel_title}\n{row_title}", loc="left", fontsize=6.5)
                if r == n_rows - 1:
                    ax.set_xlabel("zeta")
                if c == 0:
                    ax.set_ylabel("alpha")
        fig.suptitle(title, x=0.01, ha="left", fontsize=8)
        fig.tight_layout(rect=(0, 0, 0.92, 1))
        bar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
        bar.set_label("MSE (z-scored label)")
    paths = save(fig, out)
    plt.close(fig)
    return paths


def plot_error_vs_time(curves: dict[str, dict[str, tuple[ArrayLike, ArrayLike]]], out: str | Path) -> list[Path]:
    """curves: {probe: {run_name: (t0: (T,), MSE: (T,))}} -> one panel per probe, one line per run (its usual
    style), x = the window's start index inside its trajectory. returns the saved paths."""
    names = list(dict.fromkeys(n for runs in curves.values() for n in runs))
    styles = run_styles(names)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(curves), figsize=(TEXT_WIDTH, FIGURE_HEIGHT + LEGEND_HEIGHT), sharey=True,
                                 squeeze=False)
        for ax, (probe, runs) in zip(axes[0], curves.items()):
            for name, (x, y) in runs.items():
                ax.plot(x, y, label=display_name(name), linewidth=1.0, **styles[name])
            ax.set_title(f"{probe} probe", loc="left")
            ax.set_xlabel("window start index t0 in its trajectory")
        axes[0, 0].set_ylabel("val MSE, mean of alpha and zeta")
        top_legend(fig, axes[0, 0].get_legend_handles_labels()[0], ncol=len(names))
    paths = save(fig, out)
    plt.close(fig)
    return paths


READOUT_STYLES = {"gap": ("-", "o"), "mean+std": ("--", "s"), "std only": ("-.", "^")}   # (dash, marker) per readout
# Result files use the script names; figures use the report names (docs/report_outline.md, "Naming").
READOUT_LABELS = {"gap": "mean", "mean+std": "mean + std", "std only": "std"}


def plot_readout_vs_epoch(panels: dict[str, dict[str, dict[int, Curve]]], references: dict[str, float],
                          out: str | Path, ylabel: str, title_note: str = "",
                          titles: dict[str, str] | None = None) -> list[Path]:
    """panels: {run_name: {readout: {seed: (epochs, values)}}} -> one panel per run (its color), one line per readout
    (READOUT_STYLES dash and marker; mean over seeds with a +- std band when there are several);
    references: {readout: value} -> gray horizontal lines in the same dashes (the random-init encoder).
    Readouts are labelled with READOUT_LABELS; panel titles are titles[run_name], else the method's display name;
    title_note (e.g. "seed 0") follows each panel title.
    returns the saved paths."""
    styles = run_styles(list(panels))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH, FIGURE_HEIGHT + LEGEND_HEIGHT + 0.2),
                                 sharey=True, squeeze=False)
        for ax, (name, readouts) in zip(axes[0], panels.items()):
            for readout, seeds in readouts.items():
                dash, marker = READOUT_STYLES[readout]
                draw_seed_band(ax, seeds, {"color": styles[name]["color"], "linestyle": dash}, READOUT_LABELS[readout], marker)
            for readout, value in references.items():
                ax.axhline(value, color=REFERENCE_COLOR, linestyle=READOUT_STYLES[readout][0], linewidth=1.0,
                           label=f"{display_name(REFERENCE)}, {READOUT_LABELS[readout]}")
            title = (titles or {}).get(name) or re.sub(r" \(ep \d+\)$", "", display_name(method_of(name)))  # all epochs
            ax.set_title(f"{title}, {title_note}" if title_note else title, loc="left")
            ax.set_xlabel("epoch")
            ax.set_xticks(sorted({e for seeds in readouts.values() for x, _ in seeds.values() for e in x}))
        axes[0, 0].set_ylabel(ylabel)
        handles = [Line2D([], [], color=TEXT_COLOR, linestyle=d, marker=m, markersize=3, label=READOUT_LABELS[r])
                   for r, (d, m) in READOUT_STYLES.items()]
        handles += [Line2D([], [], color=REFERENCE_COLOR, linestyle=READOUT_STYLES[r][0], label=f"{display_name(REFERENCE)}, {READOUT_LABELS[r]}")
                    for r in references]
        top_legend(fig, handles, ncol=3)
    paths = save(fig, out)
    plt.close(fig)
    return paths
