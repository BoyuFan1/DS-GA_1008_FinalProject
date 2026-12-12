"""Pure parts of scripts/epoch_curve.py: checkpoint naming, the best-epoch rule, the table; and its figure."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from analysis.plots import plot_epoch_curves  # noqa: E402
from epoch_curve import best, checkpoint, render  # noqa: E402


def row(epoch: int, mean: float) -> dict:
    return {"epoch": epoch, "linear": mean, "knn": mean, "knn_alpha": mean, "knn_zeta": mean, "mean": mean,
            "rankme_pooled": 10.0, "between_share": 0.01, "source": "x"}


def test_checkpoint_of_each_epoch() -> None:
    assert checkpoint(Path("run"), 2).name == "ConvEncoder_1.pth"
    assert checkpoint(Path("run"), 14).name == "ConvEncoder_13.pth"
    assert checkpoint(Path("run"), 15).name == "last.pt"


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
                              {"pooledvc-s4": {"linear": curve, "knn": curve}}, tmp_path / "curve")

    assert [p.suffix for p in paths] == [".png", ".pdf"] and all(p.stat().st_size > 0 for p in paths)
