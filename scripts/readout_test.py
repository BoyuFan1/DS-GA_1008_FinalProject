"""Pre-registered test scores of the spatial readouts (results/readout_test_prereg.md): 13 feature sets x 3 readouts.

Usage (repo root; env THE_WELL_DATA_DIR, JEPA_CKPT_DIR, PYTHONPATH = repo root):
  python scripts/readout_test.py --print-export     # the scripts/export_stats.py command (train, val, test)
  python scripts/readout_test.py                    # split the readouts, sanity check, score, write the table

Reads <stats>/<name>_mean_std.npz (scripts/export_stats.py --splits train val test: X_<s>: (N_s, 2C) = per-channel
spatial [mean, std]) and writes one score.py file per readout, <out-dir>/<name>_<readout>.npz with X_<s>: (N_s, d),
y_<s>, ids_<s>, num_frames for s in train, val, test:
  mean        the mean half (= global average pooling, the submission's readout)   d = C
  std         the std half                                                          d = C
  mean+std    both                                                                  d = 2C
A readout file that exists is never rewritten (its sha256 is in the receipt).

Scoring, each file once with the unmodified `python score.py --test`:
  1. sanity: the mean readout of the five seed-0 encoders of results/test_table.md must reproduce its linear and kNN
     MSE (both targets) to 1e-4; otherwise stop before any other test score;
  2. the other 34 files.
The raw output of each score.py call is saved to results/readout_test/score_<step>.txt when the call ends; a step
whose output exists is read from it and never run again. Writes results/readout_test.md.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SPLITS = ("train", "val", "test")
READOUTS = ("mean", "std", "mean+std")
SEEDS = (0, 1, 2)
STATS = REPO / "embeddings" / "stats_test"
OUT_DIR = REPO / "embeddings" / "readout_test"
RAW = REPO / "results" / "readout_test"
MD = REPO / "results" / "readout_test.md"
TOLERANCE = 1e-4
FILE_NAME = {"mean": "mean", "std": "std", "mean+std": "mean_std"}
DATA_CONFIG = "configs/vicreg.yaml"   # dataset settings of every run (the same in all configs; export_stats.py checks)

# (method, epoch, seeds); checkpoint ConvEncoder_<epoch - 1>.pth, epoch 15 = last.pt
TRAINED = (("vicreg", 8, SEEDS), ("pooledvc-s4", 6, SEEDS), ("noreg", 8, (0,)), ("sigreg", 10, (0,)), ("svreg", 15, (0,)))
LABELS = {"input": "Input statistics (no encoder)", "random_init": "Random init", "vicreg": "VICReg ep 8",
          "pooledvc-s4": "Ours (pooled VC) ep 6", "noreg": "No reg. ep 8", "sigreg": "SIGReg ep 10", "svreg": "SVReg ep 15"}
# results/test_table.md (seed 0, export_npz.py exports): (linear alpha, linear zeta, linear, kNN alpha, kNN zeta, kNN)
TEST_TABLE = {"pooledvc-s4": (0.1113, 0.4552, 0.2833, 0.1372, 0.5484, 0.3428),
              "vicreg": (0.1499, 0.4538, 0.3018, 0.1836, 0.4405, 0.3121),
              "sigreg": (0.1706, 0.4229, 0.2967, 0.3336, 0.4545, 0.3941),
              "svreg": (0.1316, 0.3576, 0.2446, 0.5613, 0.5532, 0.5572),
              "noreg": (0.1555, 0.4149, 0.2852, 0.3164, 0.3269, 0.3217)}


def feature_sets() -> list[tuple[str, str, int | None, str]]:
    """(name, group, seed, export_stats source) of the 13 feature sets, in table order."""
    ckpts = Path(os.environ.get("JEPA_CKPT_DIR", "<JEPA_CKPT_DIR>"))
    sets = [("input", "input", None, "input")]
    sets += [(f"random_init-seed{k}", "random_init", k, f"random:{k}") for k in SEEDS]
    for method, epoch, seeds in TRAINED:
        for k in seeds:
            run = ckpts / f"active_matter-4frames-cnn-jepa-{method}-seed{k}"
            ckpt = run / ("last.pt" if epoch == 15 else f"ConvEncoder_{epoch - 1}.pth")
            sets.append((f"{method}-ep{epoch}-seed{k}", method, k, ckpt.as_posix()))
    return sets


def export_command() -> str:
    args = ["python", "scripts/export_stats.py", "--data-config", DATA_CONFIG, "--out-dir", "embeddings/stats_test",
            "--splits", *SPLITS]
    for name, _, _, source in feature_sets():
        args += ["--encoder", f"{name}={source}"]
    return shlex.join(args)


def readout_path(name: str, readout: str) -> Path:
    return OUT_DIR / f"{name}_{FILE_NAME[readout]}.npz"


def split_readouts(name: str) -> None:
    """<stats>/<name>_mean_std.npz -> the three readout files (X: (N, 2C) -> (N, C), (N, C), (N, 2C))."""
    src = np.load(STATS / f"{name}_mean_std.npz")
    C = src["X_train"].shape[1] // 2
    cols = {"mean": slice(0, C), "std": slice(C, 2 * C), "mean+std": slice(0, 2 * C)}
    for readout, sl in cols.items():
        path = readout_path(name, readout)
        if path.exists():
            continue
        arrays = {"num_frames": src["num_frames"]}
        for s in SPLITS:
            arrays.update({f"X_{s}": np.ascontiguousarray(src[f"X_{s}"][:, sl]), f"y_{s}": src[f"y_{s}"],
                           f"ids_{s}": src[f"ids_{s}"]})
        np.savez(path, **arrays)


def score_test(step: str, paths: list[Path]) -> str:
    """Raw output of one `python score.py --test <paths>` call, run only if results/readout_test/score_<step>.txt
    does not exist yet."""
    raw = RAW / f"score_{step}.txt"
    if raw.exists():
        return raw.read_text(encoding="utf-8")
    rel = [p.relative_to(REPO).as_posix() for p in paths]
    done = subprocess.run([sys.executable, "score.py", "--test", *rel], cwd=REPO, capture_output=True, text=True,
                          encoding="utf-8")
    if done.returncode:
        raise RuntimeError(f"score.py failed:\n{done.stderr}")
    RAW.mkdir(parents=True, exist_ok=True)
    raw.write_text(f"$ python score.py --test {' '.join(rel)}\n{done.stdout}", encoding="utf-8")
    return raw.read_text(encoding="utf-8")


def parse(output: str) -> dict[str, dict]:
    """score.py output -> {file name: {linear_alpha, linear_zeta, linear, kNN_alpha, kNN_zeta, kNN, receipt}}."""
    rows, receipts = {}, {}
    for line in output.splitlines():
        parts = line.split()
        if line.startswith("receipt "):
            receipts[parts[1]] = line
        elif parts and parts[0].endswith(".npz"):
            if "invalid:" in line:
                raise ValueError(f"score.py rejected a file: {line}")
            la, lz, lin, _, ka, kz, knn, _ = map(float, parts[-8:])
            rows[Path(parts[0]).name] = {"linear_alpha": la, "linear_zeta": lz, "linear": lin,
                                         "kNN_alpha": ka, "kNN_zeta": kz, "kNN": knn}
    for name in rows:
        rows[name]["receipt"] = receipts[name]
    return rows


def sanity(scores: dict[str, dict]) -> None:
    keys = ("linear_alpha", "linear_zeta", "linear", "kNN_alpha", "kNN_zeta", "kNN")
    for method, expected in TEST_TABLE.items():
        epoch = dict((m, e) for m, e, _ in TRAINED)[method]
        got = scores[readout_path(f"{method}-ep{epoch}-seed0", "mean").name]
        bad = [(k, got[k], e) for k, e in zip(keys, expected) if abs(got[k] - e) > TOLERANCE]
        if bad:
            raise SystemExit(f"STOP: {method} mean readout does not reproduce results/test_table.md: {bad}")
        print(f"sanity {method}: linear {got['linear']:.4f} kNN {got['kNN']:.4f} (test_table {expected[2]} / {expected[5]})")


def render(scores: dict[str, dict]) -> str:
    sets = feature_sets()
    out = ["# Readouts on test (pre-registered; post hoc, after the Dec 12 submission)", "",
           "Written by `scripts/readout_test.py`. Pre-registration: `results/readout_test_prereg.md`, committed before any",
           "test feature was computed. 13 feature sets x 3 readouts = 39 files, each scored **once** with the unmodified",
           "`python score.py --test` (sha256 prefix in the receipts); every score is reported below and nothing was changed",
           "after scoring. Model selection is unchanged: epochs frozen on val, probe settings chosen on val by score.py.",
           "The submission (`embeddings/3_People.npz`, Ours ep 6 seed 0, mean readout) is unchanged; these numbers are",
           "not a resubmission.", "",
           "MSE on test, z-scored targets. mean = (linear + kNN) / 2, computed here from the two printed values.",
           "Readouts of the per-channel spatial statistics (`scripts/export_stats.py`, eval mode, fp32, no input noise):",
           "mean = global average pooling (the submission's readout), std = per-channel population std over positions,",
           "mean+std = both. Encoders: d = 128 per half; input statistics: 11 fields x 4 frames = 44 per half.", "",
           "Sanity check (passed before the other 34 scores): the mean readout of the five seed-0 encoders reproduces",
           f"`results/test_table.md` (linear and kNN, both targets) to {TOLERANCE:g}. These five files are byte-identical",
           "to the Dec 12 test files (same sha256 prefix in the receipts; the Ours one is `3_People.npz`, `f430e55d8ea9`),",
           "so their scores are the Dec 12 scores, not new information.", "",
           "## Every score", "",
           "| feature set | seed | readout | d | linear α | linear ζ | **linear** | kNN α | kNN ζ | **kNN** | mean |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, group, seed, _ in sets:
        for readout in READOUTS:
            s = scores[readout_path(name, readout).name]
            d = s["receipt"].split("  d ")[1].split()[0]
            out.append(f"| {LABELS[group]} | {'-' if seed is None else seed} | {readout} | {d} | {s['linear_alpha']:.4f} "
                       f"| {s['linear_zeta']:.4f} | **{s['linear']:.4f}** | {s['kNN_alpha']:.4f} | {s['kNN_zeta']:.4f} "
                       f"| **{s['kNN']:.4f}** | {(s['linear'] + s['kNN']) / 2:.4f} |")
    out += ["", "## Summary (mean ± sample std over seeds 0-2 where there are 3 seeds)", "",
            "| feature set | n | readout | linear | kNN | mean |", "|---|---|---|---|---|---|"]
    groups = list(dict.fromkeys(group for _, group, _, _ in sets))
    for group in groups:
        names = [n for n, g, _, _ in sets if g == group]
        for readout in READOUTS:
            vals = np.array([[scores[readout_path(n, readout).name][k] for k in ("linear", "kNN")] for n in names])
            vals = np.column_stack([vals, vals.mean(axis=1)])
            cells = ([f"{m:.4f} ± {sd:.4f}" for m, sd in zip(vals.mean(axis=0), vals.std(axis=0, ddof=1))]
                     if len(names) > 1 else [f"{v:.4f}" for v in vals[0]])
            out.append(f"| {LABELS[group]} | {len(names)} | {readout} | " + " | ".join(cells) + " |")
    out += ["", "## Provenance", "",
            "Statistics: `" + export_command().replace(os.environ.get("JEPA_CKPT_DIR", "<JEPA_CKPT_DIR>").replace("\\", "/"),
                                                     "<JEPA_CKPT_DIR>") + "`", "",
            "Readout files: `embeddings/readout_test/<feature set>_<mean|std|mean_std>.npz` (not committed). Raw score.py",
            "output, with the exact command lines: `results/readout_test/score_sanity.txt` (the five seed-0 mean",
            "files) and `results/readout_test/score_rest.txt` (the other 34).", "",
            "## Receipt lines", "", "```text"]
    out += [scores[readout_path(name, r).name]["receipt"] for name, _, _, _ in sets for r in READOUTS]
    return "\n".join(out + ["```"]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print-export", action="store_true", help="print the export_stats.py command and exit")
    args = ap.parse_args()
    if args.print_export:
        print(export_command())
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, _, _, _ in feature_sets():
        split_readouts(name)
    first = [readout_path(f"{m}-ep{e}-seed0", "mean") for m, e, _ in TRAINED]
    scores = parse(score_test("sanity", first))
    sanity(scores)
    rest = [readout_path(n, r) for n, _, _, _ in feature_sets() for r in READOUTS]
    scores |= parse(score_test("rest", [p for p in rest if p not in first]))
    assert len(scores) == len(rest) == 39, len(scores)
    MD.write_text(render(scores), encoding="utf-8")
    print(f"wrote {MD.relative_to(REPO)}")


if __name__ == "__main__":
    main()
