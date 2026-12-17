"""Report Figures 1 and 4, redrawn on Dec 17. Reads saved result files only: no data, no checkpoints, no test.

From the repository root:
    python scripts/make_report_figures_v4.py

Figure 1, results/figures_v4/variance_split.{pdf,png}
    Between-window share of the validation feature variance of every method at its selected checkpoint (seed 0).
    Source: column "between share" of Table 1 in results/report_tables.md.
Figure 4, results/figures_v4/readout_vs_epoch.{pdf,png}
    Validation MSE (mean of the linear and kNN probe) over training with the mean and with the std readout (seed 0).
    Source: results/readout_controls/epoch_series.csv (readouts "gap" and "std only").
    Reference line: Random init with the std readout, mean of three initializations, Table 4 of results/report_tables.md.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analysis import plots  # noqa: E402  (style, colors and sizes shared by every figure of the report)

RESULTS = REPO / "results"
OUT = RESULTS / "figures_v4"
plt = plots.plt
STYLE = {**plots.STYLE, "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]}
ORDER = ("random_init", "noreg", "vicreg", "sigreg", "svreg", "pooledvc-s4")      # the order of Table 1
NAMES = {"random_init": "Random init", "noreg": "No reg.", "vicreg": "VICReg", "sigreg": "SIGReg", "svreg": "SVReg",
         "pooledvc-s4": "Ours (pooled VC)"}


def md_table(path: Path, heading: str) -> list[dict[str, str]]:
    """First pipe table under a heading that starts with `heading` -> one dict per row, keyed by the header cells."""
    section = path.read_text(encoding="utf-8").split(heading, 1)[1]
    block = re.search(r"(?m)(?:^\|[^\n]+\|[ \t]*\n?)+", section).group().splitlines()
    cells = [[c.strip().strip("*") for c in line.strip().strip("|").split("|")] for line in block]
    return [dict(zip(cells[0], row)) for row in cells[2:]]


def between_shares() -> dict[str, float]:
    """{method: between-window share in percent} at the selected checkpoints, seed 0."""
    rows = {r["method"]: 100 * float(r["between share"]) for r in md_table(RESULTS / "report_tables.md", "## Table 1:")}
    return {m: rows[NAMES[m]] for m in ORDER}


def figure_1() -> None:
    shares = between_shares()
    styles = plots.run_styles(list(ORDER))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(plots.COLUMN_WIDTH, 1.75))
        for i, m in enumerate(ORDER):
            ax.barh(i, shares[m], color=styles[m]["color"], height=0.62)
            ax.text(shares[m] + 0.15, i, f"{shares[m]:.2f}%", va="center", ha="left", color=plots.TEXT_COLOR)
        ax.set_yticks(range(len(ORDER)), [NAMES[m] for m in ORDER])
        ax.invert_yaxis()
        ax.set_xlim(0, 11)
        ax.set_xticks(range(0, 11, 2))
        ax.tick_params(axis="y", length=0)
        ax.grid(False)
        ax.set_xlabel("Between-window share of the variance (%)")
        plots.save(fig, OUT / "variance_split")
        plt.close(fig)


def epoch_series() -> dict[str, dict[str, tuple[list[int], list[float]]]]:
    """{method: {readout: (epochs, val mean of the two probes)}} for seed 0."""
    out: dict[str, dict[str, dict[int, float]]] = {}
    with open(RESULTS / "readout_controls" / "epoch_series.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["seed"]) == 0:
                out.setdefault(r["method"], {}).setdefault(r["readout"], {})[int(r["epoch"])] = float(r["val_mean"])
    return {m: {k: (sorted(v), [v[e] for e in sorted(v)]) for k, v in d.items()} for m, d in out.items()}


def random_init_std() -> float:
    """Random init with the std readout: mean over its three initializations (Table 4)."""
    rows = md_table(RESULTS / "report_tables.md", "## Table 4:")
    row = next(r for r in rows if r["features"].startswith("Random init"))
    return float(row["std"].split()[0])


def tint(color: str, white: float) -> tuple[float, float, float]:
    """color mixed with a share `white` of white (0 = the color itself)."""
    r, g, b, _ = plots.to_rgba(color)
    return tuple(c + (1 - c) * white for c in (r, g, b))


def figure_4() -> None:
    series = epoch_series()
    reference = random_init_std()
    panels = ("vicreg", "pooledvc-s4")
    styles = plots.run_styles(list(panels))
    # (label, dash, marker, line width, share of white mixed into the method color): the mean readout is the lighter line
    lines = {"std only": ("std readout", "-", "o", 1.6, 0.0), "gap": ("mean readout", (0, (4, 2)), "s", 1.1, 0.45)}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(plots.TEXT_WIDTH, 2.35), sharey=True)
        for ax, m in zip(axes, panels):
            ax.axhline(reference, color=plots.REFERENCE_COLOR, linewidth=1.0, linestyle=(0, (1.5, 1.5)), zorder=1)
            ax.text(15, reference - 0.008, "Random init, std readout", ha="right", va="top", fontsize=7,
                    color=plots.SECONDARY_TEXT_COLOR)
            for readout, (label, dash, marker, width, white) in lines.items():
                x, y = series[m][readout]
                ax.plot(x, y, color=tint(styles[m]["color"], white), linestyle=dash, linewidth=width, marker=marker,
                        markersize=3, zorder=3 if readout == "std only" else 2)
                ax.text(x[-1] + 0.35, y[-1], label, ha="left", va="center", fontsize=7, color=plots.TEXT_COLOR)
            ax.set_title(NAMES[m], loc="left")
            ax.set_xlabel("Epoch")
            ax.set_xticks(series[m]["gap"][0])
            ax.set_xlim(1.4, 18.6)
            ax.set_ylim(0.09, 0.40)
            ax.set_yticks([0.1, 0.2, 0.3, 0.4])
            ax.grid(False)
        axes[0].set_ylabel("Validation MSE, mean of the two probes")
        fig.tight_layout(w_pad=1.5)
        plots.save(fig, OUT / "readout_vs_epoch")
        plt.close(fig)


if __name__ == "__main__":
    figure_1()
    figure_4()
    print("wrote", *sorted(p.name for p in OUT.iterdir()))
