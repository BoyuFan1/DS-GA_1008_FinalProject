"""Readout headroom: the same frozen encoder read out four ways, scored on val (A3 of docs/report_analysis_spec.md).

Usage: python scripts/readout_ablation.py [--readouts DIR]

Reads <DIR>/<run>_<readout>.npz written by scripts/export_readouts.py (train and val only) for Random init,
VICReg ep 8 and Ours ep 6 (seed 0), scores each with score.py's probes on val (scripts/val_probes.py, d <= 1024;
never test), asserts that the gap readout reproduces the run's existing score.py val numbers (probe.json, 1e-4), and
writes results/readout_ablation.md. Report-only: the submission is unchanged and no test number is produced.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import score
from val_probes import check_against_score, fit_probes, load_train_val, standardized

REPO = Path(__file__).resolve().parent.parent
TABLE = REPO / "results" / "readout_ablation.md"
A3B_SECTION = "## A3b: replication and controls"
RUNS = {"random_init-seed0": ("Random init", "random_init"), "vicreg-ep8-seed0": ("VICReg ep 8", "vicreg-ep8"),
        "pooledvc-s4-ep6-seed0": ("Ours (pooled VC) ep 6", "pooledvc-s4-ep6")}   # stem: (name, results folder)
READOUTS = {"gap": ("gap", "global average"), "mean_std": ("mean+std", "per-channel mean and std over the 196 positions"),
            "pool2x2": ("pool2x2", "2 x 2 adaptive average pooling"),
            "pool2x2_std": ("pool2x2+std", "pool2x2 and the std over each 2 x 2 block"),
            "std": ("std only", "check: the std half of mean+std alone (same d as gap)")}


def score_readout(path: Path, std_only: bool = False) -> dict:
    """-> d and, per probe, the chosen setting and val MSE of alpha, zeta and their mean. std_only: keep the second
    half of the columns (the per-channel std of a mean_std file)."""
    data = load_train_val(path)
    if std_only:
        half = data["X_train"].shape[1] // 2
        data.update(X_train=data["X_train"][:, half:], X_val=data["X_val"][:, half:])
    d = data["X_train"].shape[1]
    assert d <= score.MAX_DIM, f"{path.name}: {d} dimensions, score.py allows {score.MAX_DIM}"
    X, y, _ = standardized(data)
    probes = fit_probes(X, y)
    return {"d": d, "probes": probes}


def write_table(results: dict[tuple[str, str], dict]) -> None:
    lines = ["# Readout headroom on val (A3 of docs/report_analysis_spec.md)", "",
             "Written by `scripts/readout_ablation.py`. Same frozen encoders, four readouts of the 128 x 14 x 14 feature "
             "map, exported for train and val only (`scripts/export_readouts.py`, eval mode, fp32, no input noise) and "
             "scored with score.py's probes on **val** (z-scored labels; settings chosen on val as score.py does). "
             "Report-only: our submission uses gap, and no test number is produced. The gap rows reproduce the existing "
             "score.py val numbers of each encoder (asserted to 1e-4; the gap features are bit-identical to "
             "`export_npz.py --pool avg`). Seed 0.", "",
             "| readout | what | d |", "|---|---|---|"]
    lines += [f"| {name} | {what} | {results[(next(iter(RUNS)), r)]['d']} |" for r, (name, what) in READOUTS.items()]
    lines += ["", "## Val mean of linear and kNN (each probe: mean of alpha and zeta)", "",
              "| encoder | " + " | ".join(n for n, _ in READOUTS.values()) + " |", "|---|" + "---|" * len(READOUTS)]
    for stem, (name, _) in RUNS.items():
        cells = [np.mean([results[(stem, r)]["probes"][p]["val_mse"].mean() for p in ("linear", "knn")]) for r in READOUTS]
        lines.append(f"| {name} | " + " | ".join(f"{c:.4f}" for c in cells) + " |")
    lines += ["", "## Per probe and target", "",
              "| encoder | readout | d | linear alpha | linear zeta | linear | ridge penalty | kNN alpha | kNN zeta | kNN | k |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for stem, (name, _) in RUNS.items():
        for r, (rname, _) in READOUTS.items():
            res = results[(stem, r)]
            lin, knn = res["probes"]["linear"], res["probes"]["knn"]
            lines.append(f"| {name} | {rname} | {res['d']} | {lin['val_mse'][0]:.4f} | {lin['val_mse'][1]:.4f} | "
                         f"{lin['val_mse'].mean():.4f} | {lin['setting']:g} | {knn['val_mse'][0]:.4f} | "
                         f"{knn['val_mse'][1]:.4f} | {knn['val_mse'].mean():.4f} | {knn['setting']} |")
    best_penalty = max(score.PENALTIES)
    at_edge = sorted({READOUTS[r][0] for (_, r), res in results.items()
                      if res["probes"]["linear"]["setting"] == best_penalty})
    lines += ["", "## Checks", "",
              "- gap reproduces score.py's val numbers of each encoder (asserted, 1e-4); the mean half of mean+std is "
              "bit-identical to gap (asserted); `std only` is the other half, scored alone, so it has the same d (128) as "
              "gap.",
              f"- The ridge penalty picked on val is the largest of score.py's grid ({best_penalty:g}) for: "
              f"{', '.join(at_edge)}. Those linear probes may improve with stronger regularization than the grid allows."]
    kept = ""   # the A3b section of scripts/readout_controls.py, kept on a rerun
    if TABLE.exists() and A3B_SECTION in (text := TABLE.read_text(encoding="utf-8")):
        kept = "\n" + A3B_SECTION + text.split(A3B_SECTION, 1)[1]
    TABLE.write_text("\n".join(lines) + "\n" + kept, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readouts", type=Path, default=REPO / "embeddings" / "readouts")
    args = ap.parse_args()
    results = {}
    for stem, (_, folder) in RUNS.items():
        for r in READOUTS:
            file = "mean_std" if r == "std" else r
            results[(stem, r)] = score_readout(args.readouts / f"{stem}_{file}.npz", std_only=r == "std")
        gap, mean_std = (np.load(args.readouts / f"{stem}_{r}.npz") for r in ("gap", "mean_std"))
        assert np.array_equal(mean_std["X_val"][:, :gap["X_val"].shape[1]], gap["X_val"]), f"{stem}: mean part != gap"
        check_against_score(results[(stem, "gap")]["probes"], REPO / "results" / folder / "seed0" / "probe.json")
    write_table(results)
    summary = {f"{stem}_{r}": {p: res["probes"][p]["val_mse"].tolist() for p in ("linear", "knn")}
               for (stem, r), res in results.items()}
    (REPO / "results" / "readout_ablation.json").write_text(json.dumps(summary, indent=1))
    print(TABLE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
