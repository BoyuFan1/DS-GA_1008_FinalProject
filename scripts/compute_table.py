"""Compute accounting of every training run behind a reported number (A5 of docs/report_analysis_spec.md).

Usage: python scripts/compute_table.py   (env: JEPA_CKPT_DIR, the folder holding the training runs and queue logs)
-> results/compute_table.md

Training: each run's metrics.jsonl (physics_jepa/run_utils.py): GPU and precision from its "start" events, hours and
peak allocated memory from its "end" event (perf/* lines while it has none). A run resumed after a crash or a
stop has several "start" events; its logged hours continue from the checkpoint, so work redone after the last
checkpoint is not in them. hours incl. restarts adds up the attempts (attempt_hours), which counts that redone work.
Evaluation: the per-epoch val curves (scripts/epoch_curve.py: export, score.py on val, diagnostics), timed from the
"<method>: evaluating" to the next "wrote results...epoch_curve" line of the epoch_curve*.log files.
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "compute_table.md"
PREFIX = "active_matter-4frames-cnn-jepa-"
REPORTED = [("noreg", 0), ("vicreg", 0), ("sigreg", 0), ("svreg", 0), ("pooledvc-s4", 0), ("pooledvc-s4", 1),
            ("vicreg", 1), ("pooledvc-s4", 2), ("vicreg", 2),
            ("sigreg", 1), ("svreg", 1), ("noreg", 1), ("sigreg", 2), ("svreg", 2), ("noreg", 2)]   # last six: A6
SCREENING = ["pooledvc-s1", "pooledvc-s2", "pooledvc-s3", "pooledvc-s5", "pooledvc-s6", "pooledvc-s7"]
NAMES = {"pooledvc-s4": "Ours (pooled VC)", "vicreg": "VICReg", "sigreg": "SIGReg", "svreg": "SVReg", "noreg": "No reg."}
STAMP = re.compile(r"^\[(\d\d-\d\d \d\d:\d\d)\] (.*)$")
YEAR = 2026


def attempt_hours(attempt: dict, first: bool) -> float:
    """Hours of one attempt: its end (the "end" event, else its last perf line) minus where it started (0 for the
    first attempt; a resumed one continues the checkpoint's hours, approximated by its first perf line, so up to one
    logging interval is missed)."""
    if not attempt["perf"]:
        return 0.0
    end = attempt["end"] if attempt["end"] is not None else attempt["perf"][-1]
    return end - (0.0 if first else attempt["perf"][0])


def read_run(run_dir: Path) -> dict | None:
    """metrics.jsonl of one run -> gpu, precision, epochs, hours, hours incl. restarts, peak GB, attempts;
    None if the run does not exist or has not started."""
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return None
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    starts = [l for l in lines if l.get("event") == "start"]
    ends = [l for l in lines if l.get("event") == "end"]
    attempts = []   # per "start" event: the perf/elapsed_hours it logged and its "end" hours, if it has one
    for l in lines:
        if l.get("event") == "start":
            attempts.append({"perf": [], "end": None})
        elif l.get("event") == "end" and attempts:
            attempts[-1]["end"] = l["compute/hours"]
        elif "perf/elapsed_hours" in l and attempts:
            attempts[-1]["perf"].append(l["perf/elapsed_hours"])
    epochs = max((l["val/epoch"] for l in lines if "val/epoch" in l), default=-1) + 1
    perf = [l for l in lines if "perf/elapsed_hours" in l]
    return {
        "gpu": ", ".join(sorted({s["gpu_name"] for s in starts})),
        "precision": ", ".join(sorted({str(s["mixed_precision"]) for s in starts})),
        "epochs": epochs, "attempts": len(starts), "finished": bool(ends),
        "hours": ends[-1]["compute/hours"] if ends else perf[-1]["perf/elapsed_hours"],
        "hours_incl_restarts": sum(attempt_hours(a, first=i == 0) for i, a in enumerate(attempts)),
        "peak_gb": max([e["compute/peak_mem_alloc_gb"] for e in ends] + [l["perf/peak_mem_alloc_gb"] for l in perf]),
    }


def evaluation_spans(ckpt_dir: Path) -> list[tuple[str, str, float]]:
    """(log file, method, hours) for every "<method>: evaluating" -> "wrote results...epoch_curve" span."""
    spans = []
    for log in sorted(ckpt_dir.glob("epoch_curve*.log")):
        start = None
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = STAMP.match(line)
            if not m:
                continue
            t = datetime.strptime(f"{YEAR}-{m[1]}", "%Y-%m-%d %H:%M")
            if ": evaluating epochs" in m[2]:
                start = (t, m[2].split(":")[0])
            elif m[2].startswith("wrote results") and "epoch_curve" in m[2] and start:
                spans.append((log.name, start[1], (t - start[0]).total_seconds() / 3600))
                start = None
    return spans


def main() -> None:
    ckpt_dir = Path(os.environ["JEPA_CKPT_DIR"])
    rows = ["# Compute accounting", "", "Written by `scripts/compute_table.py` from each run's `metrics.jsonl` and the "
            "evaluation logs. **Every run used one local NVIDIA GeForce RTX 4090 (24 GB)**; none ran on NYU HPC.", "",
            "## Training runs behind reported numbers", "",
            "| method | seed | epochs | GPU | mixed precision | hours (logged) | hours incl. restarts | attempts "
            "| peak memory allocated (GB) |", "|---|---|---|---|---|---|---|---|---|"]
    total, total_restarts, gpus = 0.0, 0.0, set()
    for method, seed in REPORTED:
        r = read_run(ckpt_dir / f"{PREFIX}{method}-seed{seed}")
        if r is None:
            continue
        gpus.add(r["gpu"])
        total, total_restarts = total + r["hours"], total_restarts + r["hours_incl_restarts"]
        status = "" if r["finished"] else " (running)"
        rows.append(f"| {NAMES[method]} | {seed} | {r['epochs']}{status} | {r['gpu']} | {r['precision']} | {r['hours']:.2f} "
                    f"| {r['hours_incl_restarts']:.2f} | {r['attempts']} | {r['peak_gb']:.2f} |")
    screen = [r for m in SCREENING if (r := read_run(ckpt_dir / f"{PREFIX}{m}-seed0"))]
    for r in screen:
        gpus.add(r["gpu"])
    s_hours, s_restarts = sum(r["hours"] for r in screen), sum(r["hours_incl_restarts"] for r in screen)
    spans = evaluation_spans(ckpt_dir)
    e_hours = sum(h for *_, h in spans)
    rows += ["", "Ours seed 0 is one run: 6 epochs in the screening, then resumed to 15 on the same schedule (so it "
             "has several attempts; the stage-2 attempt of Dec 12 was cut by Windows Update reboots and resumed from its "
             "checkpoint, `criterion_queue.log` 10:41, so the idle hours in between are not GPU time). The seed-0 best "
             "epochs are checkpoints of these 15-epoch runs.", "",
             "## Screening and totals", "",
             "| item | runs | hours (logged) | hours incl. restarts |", "|---|---|---|---|",
             f"| criterion screening, seed 0 ({', '.join(m.replace('pooledvc-', '') for m in SCREENING)}; 6 epochs each, "
             f"s1 continued to 15) | {len(screen)} | {s_hours:.2f} | {s_restarts:.2f} |",
             f"| training, all of the above | {len(screen) + sum(1 for m, s in REPORTED if read_run(ckpt_dir / f'{PREFIX}{m}-seed{s}'))} "
             f"| {total + s_hours:.2f} | **{total_restarts + s_restarts:.2f}** |",
             f"| per-epoch val evaluation (`scripts/epoch_curve.py`, {len(spans)} method-seed curves) | - | {e_hours:.2f} | - |",
             "", f"GPU types seen in the logs: {', '.join(sorted(gpus))}. Precision: bf16 autocast in training; every "
             "evaluation export runs in fp32 (`scripts/export_npz.py`). Not itemized: single exports and score.py runs of "
             "the pipeline (a few minutes each), the analysis exports of A3 (three encoders, about 5 min each), and CPU-only "
             "analysis. W&B holds the same per-run numbers (project of each run's config)."]
    OUT.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
