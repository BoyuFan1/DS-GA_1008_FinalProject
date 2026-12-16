"""scripts/compute_table.py: hours of resumed runs and evaluation spans from the logs."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compute_table import evaluation_spans, read_run  # noqa: E402


def write_metrics(run_dir: Path, events: list[dict]) -> None:
    run_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(e) for e in events))


def start(epoch: int) -> dict:
    return {"event": "start", "start_epoch": epoch, "gpu_name": "GPU", "mixed_precision": "bf16"}


def perf(hours: float) -> dict:
    return {"perf/elapsed_hours": hours, "perf/peak_mem_alloc_gb": 7.0, "train/epoch": 0}


def test_a_crash_after_the_checkpoint_counts_as_redone_work(tmp_path) -> None:
    # attempt 1 reaches 1.5 h and crashes; the checkpoint was at 1.2 h, attempt 2 resumes there and ends at 2.0 h
    write_metrics(tmp_path / "run", [start(0), perf(0.01), perf(1.5), start(5), perf(1.2), perf(1.9),
                                     {"val/epoch": 14}, {"event": "end", "compute/hours": 2.0, "compute/peak_mem_alloc_gb": 7.5}])
    r = read_run(tmp_path / "run")
    assert r["hours"] == 2.0 and r["attempts"] == 2 and r["epochs"] == 15 and r["peak_gb"] == 7.5
    assert r["hours_incl_restarts"] == pytest.approx(1.5 + (2.0 - 1.2))


def test_a_planned_stop_and_resume_adds_nothing(tmp_path) -> None:
    write_metrics(tmp_path / "run", [start(0), perf(0.01), perf(1.0), {"event": "end", "compute/hours": 1.1,
                                     "compute/peak_mem_alloc_gb": 7.0}, start(6), perf(1.1), perf(2.5),
                                     {"event": "end", "compute/hours": 2.6, "compute/peak_mem_alloc_gb": 7.0}])
    r = read_run(tmp_path / "run")
    assert r["hours_incl_restarts"] == pytest.approx(r["hours"])


def test_missing_run_is_none(tmp_path) -> None:
    assert read_run(tmp_path / "absent") is None


def test_evaluation_spans_pair_each_method_with_its_table(tmp_path) -> None:
    (tmp_path / "epoch_curve_x.log").write_text("\n".join([
        "[12-12 13:15] vicreg: evaluating epochs [2, 4] (the others are reused)",
        "wrote results\\collapse\\vicreg-ep2.json and figures",
        "[12-12 13:48] wrote results\\epoch_curve.md and results\\epoch_curve.png",
        "[12-12 23:30] sigreg: evaluating epochs [2] (the others are reused)",
        "[12-13 00:00] wrote results\\epoch_curve-local-seed1.md"]))
    spans = evaluation_spans(tmp_path)
    assert [(m, round(h, 3)) for _, m, h in spans] == [("vicreg", 0.55), ("sigreg", 0.5)]
