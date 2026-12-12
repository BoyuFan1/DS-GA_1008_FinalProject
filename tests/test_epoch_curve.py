"""Pure parts of scripts/epoch_curve.py: checkpoint naming, the best-epoch rule, the table; and its figure."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from analysis.plots import label_above, plot_epoch_curve_slides, plot_epoch_curves  # noqa: E402
import torch  # noqa: E402

from epoch_curve import REPO as SCRIPT_REPO, available, best, checkpoint, render, result_dirs, table_path  # noqa: E402


def row(epoch: int, mean: float) -> dict:
    return {"epoch": epoch, "linear": mean, "knn": mean, "knn_alpha": mean, "knn_zeta": mean, "mean": mean,
            "rankme_pooled": 10.0, "between_share": 0.01, "source": "x"}


def test_checkpoint_of_each_epoch() -> None:
    assert checkpoint(Path("run"), 2).name == "ConvEncoder_1.pth"
    assert checkpoint(Path("run"), 14).name == "ConvEncoder_13.pth"
    assert checkpoint(Path("run"), 15).name == "last.pt"


def test_available_skips_missing_and_unfinished_checkpoints(tmp_path) -> None:
    torch.save({"epoch": 9}, tmp_path / "last.pt")
    (tmp_path / "ConvEncoder_1.pth").touch()

    assert available(tmp_path, 2) and not available(tmp_path, 4) and not available(tmp_path, 15)
    torch.save({"epoch": 15}, tmp_path / "last.pt")
    assert available(tmp_path, 15)


def test_best_is_lowest_mean_then_earliest_epoch() -> None:
    assert best([row(2, 0.4), row(6, 0.3), row(15, 0.35)])["epoch"] == 6
    assert best([row(8, 0.3), row(4, 0.3)])["epoch"] == 4


def test_render_marks_the_best_epoch_and_summarizes() -> None:
    md = render({"a": [row(2, 0.4), row(6, 0.3), row(15, 0.35)], "b": [row(15, 0.2)]}, seed=0)

    assert "| 6 | 0.3000 | 0.3000 | 0.3000 | 0.3000 | **0.3000** |" in md
    assert "| a | 6 | 0.3000 | 0.3000 | **0.3000** | 0.3500 | 2, 6, 15 |" in md
    assert "| b | 15 |" in md


def test_epoch_curve_figure(tmp_path) -> None:
    curve = ([2, 4, 15], [0.4, 0.3, 0.35])
    paths = plot_epoch_curves({"pooledvc-s4": curve, "vicreg": curve},
                              {"pooledvc-s4": {"linear": curve, "knn": curve}}, tmp_path / "curve",
                              labels={"pooledvc-s4": "Ours (pooled VC)"}, best={"pooledvc-s4": (4, 0.3)})

    assert [p.suffix for p in paths] == [".png", ".pdf"] and all(p.stat().st_size > 0 for p in paths)
    slides = plot_epoch_curve_slides({"pooledvc-s4": curve}, tmp_path / "slides", best={"pooledvc-s4": (4, 0.3)})
    assert all(p.stat().st_size > 0 for p in slides)


def test_star_labels_avoid_each_other_and_the_nearest_curve() -> None:
    means = {"a": ([2, 8], [0.30, 0.27]), "b": ([2, 8], [0.35, 0.29]), "c": ([2, 8], [0.40, 0.39]),
             "d": ([2, 8], [0.20, 0.35])}
    best = {"a": (8, 0.27), "b": (8, 0.29), "c": (8, 0.39)}
    assert not label_above("a", 8, 0.27, means, best)  # lowest of two stars at epoch 8
    assert label_above("b", 8, 0.29, means, best)       # the other one goes above
    assert label_above("c", 8, 0.39, means, best)       # curve d is right below, nothing above


def test_suffixed_runs_never_share_folders_with_local_seed0() -> None:
    results = SCRIPT_REPO / "results"
    assert result_dirs("vicreg", 15, 0) == [results / "vicreg-ep15" / "seed0", results / "vicreg" / "seed0"]
    assert result_dirs("vicreg", 15, 0, "-hpc") == [results / "vicreg-ep15-hpc" / "seed0"]
    assert result_dirs("vicreg", 8, 1, "-hpc") == [results / "vicreg-ep8-hpc" / "seed1"]
    assert table_path(0, "") == results / "epoch_curve.md"
    assert table_path(0, "-hpc") == results / "epoch_curve-hpc-seed0.md"
    assert table_path(1, "") == results / "epoch_curve-seed1.md"
    md = render({"a": [row(2, 0.4)]}, seed=0, suffix="-hpc")
    assert md.startswith("# Per-epoch val probe curve (seed 0, runs hpc)") and "screening" not in md
