"""End-to-end test of scripts/make_figures_v2.py on a synthetic results/ folder (several runs and seeds);
the tests of scripts/make_figures.py (figures-report 7822ffd) plus --runs, eight runs and epoch labels."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.container import ErrorbarContainer

from analysis.plots import display_name, plot_bars, run_styles

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from make_figures_v2 import figure_probe_mse, figure_rankme, find_runs, split_note  # noqa: E402

FIGURES = ("spectrum_pooled", "rankme", "dim_std_pooled", "probe_mse", "pca_alpha", "pca_zeta", "pca_time")


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])


def write_seed(seed_dir: Path, g: np.random.Generator, n: int = 30, d: int = 8, tokens: bool = True) -> None:
    """One results/<run>/seed<k>/ folder in the format scripts/run_pipeline.py writes."""
    seed_dir.mkdir(parents=True)
    probe = {p: {"alpha": float(g.uniform(0.1, 0.6)), "zeta": float(g.uniform(0.3, 0.7))} for p in ("linear", "knn")}
    (seed_dir / "probe.json").write_text(json.dumps({"split": "val", **probe}))
    levels = {"pooled": {"d": d, "rankme": float(g.uniform(1, d))}}
    if tokens:
        levels["tokens"] = {"d": d, "rankme": float(g.uniform(1, d))}
    (seed_dir / "collapse.json").write_text(json.dumps({**levels, "pca_pooled_variance_share": [0.995, 0.004]}))
    s = np.sort(g.uniform(0, 5, d))[::-1]
    write_csv(seed_dir / "spectrum_pooled.csv", ["index", "singular_value"], [[i, v] for i, v in enumerate(s)])
    write_csv(seed_dir / "dim_std_pooled.csv", ["dim", "std"], [[i, v] for i, v in enumerate(g.uniform(0, 1, d))])
    write_csv(seed_dir / "pca_val.csv", ["id", "pc1", "pc2", "alpha", "zeta"],
              [[f"f.hdf5:0:{i}", *g.normal(size=2), g.choice([-1, -3, -5]), g.choice([1, 9, 17])] for i in range(n)])


def test_runs_are_found_in_figure_order_with_seeds_sorted(tmp_path: Path) -> None:
    for run, seed in [("mycrit", 0), ("noreg", 0), ("vicreg", 10), ("vicreg", 2), ("random_init", 0)]:
        (tmp_path / run / f"seed{seed}").mkdir(parents=True)
        (tmp_path / run / f"seed{seed}" / "probe.json").write_text("{}")
    (tmp_path / "collapse" / "seedless").mkdir(parents=True)

    runs = find_runs(tmp_path)

    assert list(runs) == ["random_init", "vicreg", "noreg", "mycrit"]
    assert [d.name for d in runs["vicreg"]] == ["seed2", "seed10"]


def test_every_figure_is_written(tmp_path: Path) -> None:
    g = np.random.default_rng(0)
    results = tmp_path / "results"
    write_seed(results / "random_init" / "seed0", g)
    for seed in range(3):
        write_seed(results / "vicreg" / f"seed{seed}", g)
    write_seed(results / "mycrit" / "seed0", g, tokens=False)

    subprocess.run([sys.executable, "scripts/make_figures_v2.py", "--results", str(results),
                    "--out", str(tmp_path / "fig")], cwd=REPO, check=True, capture_output=True)

    for name in FIGURES:
        for ext in (".png", ".pdf"):
            assert (tmp_path / "fig" / f"{name}{ext}").stat().st_size > 0


def test_error_bars_only_with_two_or_more_seeds(tmp_path: Path) -> None:
    panels = {"p": {"vicreg": {"linear": [0.30, 0.32, 0.31]}, "sigreg": {"linear": [0.25]}}}
    fig = plot_bars(panels, tmp_path / "bars", "MSE")
    bars = [c for c in fig.axes[0].containers if isinstance(c, ErrorbarContainer)]
    assert len(bars) == 1  # vicreg (3 seeds) has an error bar, sigreg (1 seed) has none


def test_bar_titles_name_the_seeds(tmp_path: Path) -> None:
    g = np.random.default_rng(0)
    results = tmp_path / "results"
    for run in ("random_init", "vicreg", "sigreg"):
        write_seed(results / run / "seed0", g)
    single = find_runs(results)
    for seed in (1, 2):
        for run in ("vicreg", "sigreg"):
            write_seed(results / run / f"seed{seed}", g)
    several = find_runs(results)

    assert split_note(single) == "val, seed 0"
    for runs, expected in ((single, "seed 0"), (several, "seeds")):
        titles = [ax.get_title(loc="left") for figure in (figure_rankme, figure_probe_mse)
                  for ax in figure(runs, tmp_path / "fig").axes]
        assert titles and all(expected in t for t in titles), titles


def test_runs_option_keeps_the_given_runs_in_order(tmp_path: Path) -> None:
    for run in ("random_init", "vicreg", "vicreg-ep8", "pooledvc-s4", "sigreg"):
        (tmp_path / run / "seed0").mkdir(parents=True)
        (tmp_path / run / "seed0" / "probe.json").write_text("{}")

    assert list(find_runs(tmp_path, ["pooledvc-s4", "vicreg-ep8", "random_init"])) == \
        ["random_init", "pooledvc-s4", "vicreg-ep8"]
    with pytest.raises(ValueError):
        find_runs(tmp_path, ["vicreg-ep99"])


def test_eight_runs_fit_and_every_method_keeps_its_color() -> None:
    names = ["vicreg-ep8", "sigreg", "noreg", "svreg", "pooledvc-s4", "pooledvc-s4-ep6", "a", "b"]
    styles = run_styles(["random_init", *names])

    assert len({s["color"] for n, s in styles.items() if n != "random_init"}) == 8
    assert styles["vicreg-ep8"] == run_styles(["vicreg"])["vicreg"]
    assert run_styles(["vicreg", "vicreg-ep8"])["vicreg-ep8"] != run_styles(["vicreg"])["vicreg"]
    with pytest.raises(ValueError):
        run_styles([*names, "c"])


def test_ours_main_color_alone_and_for_the_earlier_epoch_lighter_shade_for_the_later() -> None:
    both = run_styles(["pooledvc-s4", "pooledvc-s4-ep6"])
    alone = run_styles(["pooledvc-s4"])["pooledvc-s4"]

    assert both["pooledvc-s4-ep6"] == alone and both["pooledvc-s4"] != alone
    assert alone["color"] not in {run_styles([b])[b]["color"] for b in ("vicreg", "sigreg", "svreg", "noreg")}


def test_display_names_of_the_new_runs() -> None:
    assert [display_name(n) for n in ("pooledvc-s4-ep6", "pooledvc-s4", "vicreg-ep8", "sigreg-ep4", "x-ep2")] == \
        ["Ours (ep 6)", "Ours (ep 15)", "VICReg (ep 8)", "SIGReg (ep 4)", "x-ep2"]
