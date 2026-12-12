"""Pure parts of scripts/run_queue_criterion.py: NaN detection, ranking, the screening table."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from run_queue_criterion import bad_number, done, pooled_cov_label, ranked_variants, render  # noqa: E402


def row(name: str, stage: str, mean: float, status: str = "ok", epochs: int = 6, variant: str | None = None) -> dict:
    return {"name": name, "seed": 0, "stage": stage, "epochs": epochs, "coeff": 45, "variant": variant,
            "status": status, "commit": "abc1234", "linear": mean, "knn": mean, "mean": mean}


def test_bad_number_flags_nan_and_inf_losses_only() -> None:
    assert bad_number({"train/loss": float("nan")}) == "train/loss"
    assert bad_number({"val/loss": float("inf")}) == "val/loss"
    assert bad_number({"train/loss": 1.0, "train/lr": float("nan")}) is None


def test_ranking_uses_finished_stage_one_runs_by_mean() -> None:
    state = {"rows": [row("pooledvc-s1-ep6", "1", 0.30, variant="s1"), row("pooledvc-s2-ep6", "1", 0.25, variant="s2"),
                      row("pooledvc-s3-ep6", "1", 0.10, status="nan train/loss", variant="s3"),
                      row("vicreg-ep6", "refs", 0.05), row("pooledvc-s4-ep6", "1", 0.28, variant="s4")], "notes": []}

    assert ranked_variants(state) == ["s2", "s4", "s1"]
    assert done(state, "pooledvc-s2-ep6")["mean"] == 0.25 and done(state, "pooledvc-s3-ep6") is None


def test_pooled_cov_label() -> None:
    assert pooled_cov_label({"use_cov": True, "cov_coeff": 1.0}) == "cov x 1"
    assert pooled_cov_label({"use_cov": True, "cov_coeff": 25.0, "cov_mode": "corr"}) == "corr x 25"
    assert pooled_cov_label({"use_cov": False, "cov_coeff": 1.0}) == "off"


def test_render_sorts_and_lists_failures() -> None:
    state = {"rows": [row("b-ep6", "1", 0.3), row("a-ep6", "refs", 0.2), row("c", "2", 0.25, epochs=15),
                      row("d-ep6", "1", 0.1, status="failed after 3 attempts")], "notes": ["promoted b"]}

    md = render(state)

    assert md.index("| a-ep6 |") < md.index("| b-ep6 |") and "| c | 2 | 15 |" in md
    assert "- d-ep6 (stage 1): failed after 3 attempts" in md and "- promoted b" in md
