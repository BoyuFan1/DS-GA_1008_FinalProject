"""Overnight screening queue for criterion v0 (pooled_vc), docs/criterion_v0_spec.md. Val only; never --test.

Usage: python scripts/run_queue_criterion.py [--stages refs 1 2 3] [--seed 0]
Env: THE_WELL_DATA_DIR, JEPA_CKPT_DIR (absolute; holds the baseline runs and gets the new ones),
WANDB_ENTITY / WANDB_PROJECT for online logging.

Stages (each run: train -> export (eval, no noise) -> score.py on val -> diagnostics -> results/<name>/seed<k>/):
  refs  the baselines' ConvEncoder_5.pth (after 6 of their 15 epochs; vicreg, sigreg, svreg, noreg): no training
  1     pooledvc-s1..s4 at the configs' coeff c, 6 epochs of the 15-epoch schedule (train.stop_after_epochs=6)
  2     resume the stage-1 top-1, then top-2, from epoch 6 to 15 (same run directory, same schedule)
  3     the stage-1 top-1 at coeff 0.3c, 3c, 10c, 6 epochs
Ranking rule: mean of val linear MSE and val kNN MSE (lower is better), among stage-1 runs that finished.

After every run (finished or failed) its row goes to results/criterion_screen.json and
results/criterion_screen.md, which are committed with results/<name>/seed<k>/ and pushed
(scripts/run_pipeline.push_results: rebase on origin first, skip the push if origin changed queue code).

Robustness: W&B is probed before each run; if it is unreachable the run logs offline (WANDB_MODE=offline),
and every retry is offline, so a W&B outage never stops a run (wandb sync the offline runs later). A
training attempt is retried from last.pt (up to TRAIN_ATTEMPTS) after a crash or a stall (no new line
in metrics.jsonl for STALL_MINUTES); a NaN/inf loss stops the run without retry. A run that fails is
recorded and skipped, and the queue continues. A finished run or evaluation is never repeated, so the
queue can be restarted with the same command.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from physics_jepa.run_utils import LAST_CHECKPOINT
from physics_jepa.utils.hydra import compose
from run_pipeline import (EMBEDDINGS, QUEUE_CODE, REPO, diagnostics, finished, git, push_results, run, run_dir_of,
                          run_facts, score_val, write_run_files)

VARIANTS = ("s1", "s2", "s3", "s4")
REFERENCES = ("vicreg", "sigreg", "svreg", "noreg")
SCREEN_EPOCHS = 6
SWEEP = (0.3, 3, 10)        # multiples of the configs' coeff c, in this order
PROMOTE = 2                 # stage 2 resumes the top-1, then the top-2
TRAIN_ATTEMPTS = 3
STALL_MINUTES = 45          # no new metrics.jsonl line for this long: kill and retry from last.pt
EXIT_GRACE_MINUTES = 15     # the "end" event is written but the process has not exited (e.g. W&B upload)
POLL_SECONDS = 30
STATE = REPO / "results" / "criterion_screen.json"
SCREEN = REPO / "results" / "criterion_screen.md"
CONFIGS = REPO / "configs"


def code_commit() -> str:
    """Last commit that changed code the queue runs (QUEUE_CODE and this script), +dirty if such tracked files have
    uncommitted changes. HEAD itself moves with every results commit, so it would not name the code."""
    paths = [*QUEUE_CODE, "scripts/run_queue_criterion.py"]
    commit = git("log", "-1", "--format=%h", "--abbrev=7", "--", *paths).stdout.strip() or "unknown"
    return commit + ("+dirty" if git("status", "--porcelain", "--untracked-files=no", "--", *paths).stdout.strip() else "")


def log(msg: str) -> None:
    print(f"[{datetime.now():%m-%d %H:%M}] {msg}", flush=True)


# ---- W&B and the training process ----

def wandb_reachable() -> bool:
    """True if the W&B API answers within a minute (the configured server, entity from the env)."""
    probe = "import wandb; wandb.Api(timeout=30).viewer"
    try:
        return subprocess.run([sys.executable, "-c", probe], capture_output=True, timeout=90).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def kill_tree(proc: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    proc.wait()


def bad_number(record: dict) -> str | None:
    """A train/val loss that is NaN or inf in one metrics.jsonl record -> its key, else None."""
    for key in ("train/loss", "val/loss"):
        value = record.get(key)
        if isinstance(value, float) and not math.isfinite(value):
            return key
    return None


def watch(proc: subprocess.Popen, metrics: Path) -> str:
    """Wait for one training attempt -> "exited <code>", "nan <key>", "stalled" or "hung after end"."""
    offset = metrics.stat().st_size if metrics.exists() else 0
    last_progress, ended_at = time.time(), None
    while True:
        try:
            code = proc.wait(timeout=POLL_SECONDS)
            return f"exited {code}"
        except subprocess.TimeoutExpired:
            pass
        if metrics.exists() and metrics.stat().st_size > offset:
            with open(metrics, encoding="utf-8") as f:
                f.seek(offset)
                lines = f.read().splitlines()
                offset = f.tell()
            last_progress = time.time()
            for line in lines:
                record = json.loads(line)
                if key := bad_number(record):
                    kill_tree(proc)
                    return f"nan {key}"
                if record.get("event") == "end":
                    ended_at = time.time()
        if ended_at is not None and time.time() - ended_at > EXIT_GRACE_MINUTES * 60:
            kill_tree(proc)
            return "hung after end"
        if time.time() - last_progress > STALL_MINUTES * 60:
            kill_tree(proc)
            return "stalled"


def train(config: Path, overrides: list[str], run_dir: Path, until_epoch: int) -> tuple[str, str]:
    """Train (or resume) until last.pt is at until_epoch -> (status "ok" | "nan ..." | "failed ...", W&B mode)."""
    mode = "online" if wandb_reachable() else "offline"
    for attempt in range(1, TRAIN_ATTEMPTS + 1):
        if finished(run_dir, until_epoch):
            return "ok", mode
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "physics_jepa.train_jepa", str(config), *overrides]
        log(f"attempt {attempt} (W&B {mode}): {' '.join(cmd)}")
        with open(run_dir.parent / f"{run_dir.name}.train.log", "a", encoding="utf-8") as out:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT,
                                    env={**os.environ, "WANDB_MODE": mode})
            outcome = watch(proc, run_dir / "metrics.jsonl")
        log(f"attempt {attempt}: {outcome}")
        if outcome.startswith("nan"):
            return outcome, mode
        mode = "offline"  # a failed attempt may be W&B's: never depend on it again for this run
    return ("ok", mode) if finished(run_dir, until_epoch) else (f"failed after {TRAIN_ATTEMPTS} attempts", mode)


# ---- evaluation, state and the screening table ----

def evaluate(name: str, seed: int, epochs: int, export_args: list[str], facts: dict) -> dict:
    """export -> score (val) -> diagnostics -> results/<name>/seed<seed>/ -> the row's numbers."""
    npz = EMBEDDINGS / f"{name}-seed{seed}.npz"
    if run([sys.executable, "scripts/export_npz.py", *export_args, "--out", str(npz), "--tokens", "val"]).returncode:
        raise RuntimeError(f"export of {name} failed")
    out_dir = REPO / "results" / name / f"seed{seed}"
    s = score_val(npz)
    c = diagnostics(npz, f"{name}-seed{seed}", out_dir)
    write_run_files(out_dir, npz, name, seed, str(epochs), s, facts)
    return {"linear_alpha": s["linear_alpha"], "linear_zeta": s["linear_zeta"], "linear": s["linear"],
            "knn_alpha": s["knn_alpha"], "knn_zeta": s["knn_zeta"], "knn": s["knn"],
            "mean": (s["linear"] + s["knn"]) / 2, "rankme_pooled": c["pooled"]["rankme"],
            "rankme_tokens": c.get("tokens", {}).get("rankme"), "between_share": c.get("between_share"), **facts}


def load_state() -> dict:
    """{"rows": [one dict per run, in the order they ended], "notes": [decisions, e.g. promotions]}."""
    return json.loads(STATE.read_text()) if STATE.exists() else {"rows": [], "notes": []}


def done(state: dict, name: str) -> dict | None:
    """The finished row of a run, if any."""
    return next((r for r in state["rows"] if r["name"] == name and r["status"] == "ok"), None)


def fmt(value: object, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def table(rows: list[dict]) -> list[str]:
    head = ("| run | stage | epochs | coeff | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | mean | RankMe pooled "
            "| RankMe tokens | between share | val loss | GPU h | W&B | commit |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        lines.append(f"| {r['name']} | {r['stage']} | {r['epochs']} | {fmt(r.get('coeff'), 'g')} "
                     f"| {fmt(r.get('linear_alpha'), '.4f')} | {fmt(r.get('linear_zeta'), '.4f')} | {fmt(r.get('linear'), '.4f')} "
                     f"| {fmt(r.get('knn_alpha'), '.4f')} | {fmt(r.get('knn_zeta'), '.4f')} | {fmt(r.get('knn'), '.4f')} "
                     f"| **{fmt(r.get('mean'), '.4f')}** | {fmt(r.get('rankme_pooled'), '.2f')} "
                     f"| {fmt(r.get('rankme_tokens'), '.2f')} | {fmt(r.get('between_share'), '.4f')} "
                     f"| {fmt(r.get('val_loss'), '.4f')} | {fmt(r.get('hours'), '.2f')} | {r.get('wandb', '-')} "
                     f"| {r['commit']} |")
    return lines


def render(state: dict) -> str:
    ok = [r for r in state["rows"] if r["status"] == "ok"]
    short = sorted((r for r in ok if r["epochs"] == SCREEN_EPOCHS), key=lambda r: r["mean"])
    full = sorted((r for r in ok if r["epochs"] != SCREEN_EPOCHS), key=lambda r: r["mean"])
    failed = [r for r in state["rows"] if r["status"] != "ok"]
    out = ["# Criterion v0 (pooled_vc) screening (val, seed 0)", "",
           "Written by `scripts/run_queue_criterion.py` after every run (docs/criterion_v0_spec.md). All numbers are",
           "val (score.py without --test): MSE of the linear and kNN probes on z-scored alpha and zeta; **mean** =",
           "(linear + kNN) / 2, the ranking rule. 6-epoch rows: 6 epochs of the 15-epoch cosine schedule; the baseline",
           "references (`<baseline>-ep6`) are the baselines' own ConvEncoder_5.pth, not retrained. between share =",
           "pooled variance / token variance (`analysis.collapse.between_share`). W&B: logging mode of the run",
           "(offline runs are synced later). commit: last commit of the code the queue runs (+dirty: uncommitted changes to it).", "",
           "## 6-epoch runs, sorted by mean", "", *table(short), "",
           "## Full runs (15 epochs), sorted by mean", "", *(table(full) if full else ["(none yet)"]), "",
           "## Decisions", "", *([f"- {n}" for n in state["notes"]] or ["(none yet)"]), ""]
    if failed:
        out += ["## Failed runs (skipped)", "",
                *[f"- {r['name']} (stage {r['stage']}): {r['status']}" for r in failed], ""]
    return "\n".join(out)


def save_and_push(state: dict, message: str, extra: list[Path]) -> None:
    """Write the screen files, commit them with `extra` (results folders), rebase on origin and push."""
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    SCREEN.write_text(render(state), encoding="utf-8")
    rel = [str(p.relative_to(REPO)) for p in (STATE, SCREEN, *extra) if p.exists()]
    git("add", "--", *rel)
    committed = git("commit", "-m", f"{message}\n\nWritten by scripts/run_queue_criterion.py.", "--", *rel)
    log(committed.stdout.strip().splitlines()[0] if committed.returncode == 0 else committed.stderr.strip())
    log(push_results())


def record(state: dict, row: dict) -> None:
    """Append one run's row (finished or failed) and publish it."""
    row = {**row, "ended": datetime.now().isoformat(timespec="minutes")}
    state["rows"].append(row)
    out_dir = REPO / "results" / row["name"] / f"seed{row['seed']}"
    save_and_push(state, f"Results: {row['name']} seed {row['seed']} ({row['status']}; criterion stage {row['stage']})",
                  [out_dir] if row["status"] == "ok" else [])


def note(state: dict, text: str) -> None:
    log(text)
    state["notes"].append(f"{datetime.now():%m-%d %H:%M} {text}")
    save_and_push(state, f"Criterion queue: {text}", [])


# ---- the stages ----

def val_loss_at(metrics: Path, epoch: int) -> float | None:
    """val/loss logged after 0-based epoch `epoch` in a run's metrics.jsonl."""
    for line in metrics.read_text().splitlines():
        r = json.loads(line)
        if r.get("val/epoch") == epoch and "val/loss" in r:
            return r["val/loss"]
    return None


def stage_refs(state: dict, seed: int, ckpt_dir: Path) -> None:
    for base in REFERENCES:
        name = f"{base}-ep{SCREEN_EPOCHS}"
        if done(state, name):
            continue
        run_dir = ckpt_dir / f"active_matter-4frames-cnn-jepa-{base}-seed{seed}"
        ckpt = run_dir / f"ConvEncoder_{SCREEN_EPOCHS - 1}.pth"
        row = {"name": name, "seed": seed, "stage": "refs", "epochs": SCREEN_EPOCHS, "coeff": None, "wandb": "-"}
        try:
            row |= evaluate(name, seed, SCREEN_EPOCHS, ["--config", str(run_dir / "config.yaml"), "--ckpt", str(ckpt)],
                            {"val_loss": val_loss_at(run_dir / "metrics.jsonl", SCREEN_EPOCHS - 1)})
            row["status"] = "ok"
        except Exception as e:  # noqa: BLE001 - a failed run is recorded and skipped
            row["status"] = f"evaluation failed: {e}"
        row["commit"] = code_commit()
        record(state, row)


def screen_run(state: dict, seed: int, stage: str, variant: str, coeff: float | None, until_epoch: int) -> dict | None:
    """Train one pooled_vc run (or resume it) to until_epoch and evaluate it -> its row, or None if it failed.

    coeff None: the config's coeff and run name; else run name pooledvc-<variant>-c<coeff>.
    6-epoch evaluations are named <run_name>-ep6; full ones <run_name>.
    """
    config = CONFIGS / f"pooledvc-{variant}.yaml"
    base = compose(str(config), [f"seed={seed}"])
    run_name = base.train.run_name if coeff is None else f"pooledvc-{variant}-c{coeff:g}"
    name = f"{run_name}-ep{SCREEN_EPOCHS}" if until_epoch == SCREEN_EPOCHS else run_name
    if row := done(state, name):
        return row
    overrides = [f"seed={seed}", f"train.stop_after_epochs={until_epoch if until_epoch < base.train.num_epochs else 'null'}"]
    if coeff is not None:
        overrides += [f"train.pooled_reg.coeff={coeff:g}", f"train.run_name={run_name}"]
    cfg = compose(str(config), overrides)
    run_dir = run_dir_of(cfg)
    row = {"name": name, "seed": seed, "stage": stage, "epochs": until_epoch, "coeff": cfg.train.pooled_reg.coeff,
           "variant": variant}
    log(f"stage {stage}: {name} ({run_dir.name}, to epoch {until_epoch})")
    status, row["wandb"] = train(config, overrides, run_dir, until_epoch)
    if status == "ok":
        try:
            row |= evaluate(name, seed, until_epoch,
                            ["--config", str(run_dir / "config.yaml"), "--ckpt", str(run_dir / LAST_CHECKPOINT)],
                            run_facts(run_dir))
        except Exception as e:  # noqa: BLE001 - a failed run is recorded and skipped
            status = f"evaluation failed: {e}"
    row["status"] = status
    row["commit"] = code_commit()
    record(state, row)
    return row if status == "ok" else None


def guarded(state: dict, seed: int, stage: str, variant: str, coeff: float | None, until_epoch: int) -> None:
    """screen_run; anything unexpected is logged and recorded as a failed run, and the queue goes on."""
    try:
        screen_run(state, seed, stage, variant, coeff, until_epoch)
    except Exception as e:  # noqa: BLE001
        log(f"stage {stage} pooledvc-{variant} coeff {coeff}: unexpected error {e!r}")
        record(state, {"name": f"pooledvc-{variant}" + ("" if coeff is None else f"-c{coeff:g}"), "seed": seed,
                       "stage": stage, "epochs": until_epoch, "coeff": coeff, "variant": variant,
                       "status": f"queue error: {e!r}", "commit": code_commit()})


def ranked_variants(state: dict) -> list[str]:
    """Stage-1 variants that finished, best (lowest mean of linear and kNN) first."""
    rows = [r for r in state["rows"] if r["stage"] == "1" and r["status"] == "ok"]
    return [r["variant"] for r in sorted(rows, key=lambda r: r["mean"])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["refs", "1", "2", "3"], choices=["refs", "1", "2", "3"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for var in ("THE_WELL_DATA_DIR", "JEPA_CKPT_DIR"):
        if var not in os.environ:
            ap.error(f"set {var}")
    ckpt_dir = Path(os.environ["JEPA_CKPT_DIR"])
    if not ckpt_dir.is_absolute() or "seed" in str(ckpt_dir):
        ap.error("JEPA_CKPT_DIR must be absolute and must not contain 'seed' (train.py picks the W&B project by it)")
    os.environ["PYTHONPATH"] = str(REPO)  # children import this worktree's code, not an editable install's

    state = load_state()
    if "refs" in args.stages:
        stage_refs(state, args.seed, ckpt_dir)
    if "1" in args.stages:
        for variant in VARIANTS:
            guarded(state, args.seed, "1", variant, None, SCREEN_EPOCHS)
    ranking = ranked_variants(state)
    num_epochs = compose(str(CONFIGS / "pooledvc-s1.yaml")).train.num_epochs
    if "2" in args.stages:
        promoted = ranking[:PROMOTE]
        note(state, f"stage 2 promotes {', '.join('pooledvc-' + v for v in promoted) or 'nothing'} "
                    f"(stage-1 ranking by mean: {', '.join(ranking) or 'none finished'})")
        for variant in promoted:
            guarded(state, args.seed, "2", variant, None, num_epochs)
    if "3" in args.stages and ranking:
        top, c = ranking[0], compose(str(CONFIGS / f"pooledvc-{ranking[0]}.yaml")).train.pooled_reg.coeff
        note(state, f"stage 3 sweeps pooledvc-{top} at coeff {', '.join(f'{m * c:g}' for m in SWEEP)} (c = {c:g})")
        for multiple in SWEEP:
            guarded(state, args.seed, "3", top, round(multiple * c, 6), SCREEN_EPOCHS)
    log("queue done")


if __name__ == "__main__":
    main()
