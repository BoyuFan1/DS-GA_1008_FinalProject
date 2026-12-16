"""Replication and controls of the spatial-std readout (A3b of docs/report_analysis_spec.md). Val and train only.

Usage: python scripts/readout_controls.py [--stats DIR] [--embeddings DIR ...]
       python scripts/readout_controls.py --plot-only   (redraw the figure from the saved JSON)

Reads <stats>/<name>_mean_std.npz (scripts/export_stats.py: per-channel spatial mean and std, train and val) and
scores three readouts of each with score.py's probes on val (scripts/val_probes.py): gap (the mean half, = the
global average the submission uses), mean+std (all), std only (the std half). Before scoring, the gap half of every
encoder that has an export_npz.py export is asserted bit-identical to it (train and val).
  1. seeds 0-2: Random init (three initializations), VICReg ep 8, Ours ep 6;
  2. seed 0: No reg. ep 8, SIGReg ep 10, SVReg ep 15;
  3. epoch series of Ours and VICReg (every seed whose files exist) -> results/figures_v3/readout_vs_epoch.*;
  4. no encoder: the same statistics of the input tensor (11 field channels x 4 frames over 224 x 224);
  5. train out-of-fold (A2's 5-fold GroupKFold by trajectory, the val-chosen settings), gap vs mean+std
     (the three seed-0 encoders, and the input statistics);
  6. variance tree (train, standardized) of each readout.
Writes results/readout_controls.json, results/readout_controls/epoch_series.csv, and the "## A3b" section of
results/readout_ablation.md (everything from that heading on is replaced).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analysis.collapse import variance_tree
from analysis.plots import plot_readout_vs_epoch
from error_anatomy import oof_predictions, trajectory_of
from val_probes import fit_probes, load_train_val, standardized

REPO = Path(__file__).resolve().parent.parent
MD = REPO / "results" / "readout_ablation.md"
JSON_OUT = REPO / "results" / "readout_controls.json"
CSV_DIR = REPO / "results" / "readout_controls"
FIGURE = REPO / "results" / "figures_v3" / "readout_vs_epoch"
SECTION = "## A3b: replication and controls"
READOUTS = ("gap", "mean+std", "std only")
SEEDS = (0, 1, 2)
EPOCHS = (2, 4, 6, 8, 10, 12, 14, 15)
FINAL_EPOCH = 15
FROZEN = {"vicreg": 8, "pooledvc-s4": 6}
OTHERS = {"noreg": 8, "sigreg": 10, "svreg": 15}
NAMES = {"random_init": "Random init", "vicreg": "VICReg", "pooledvc-s4": "Ours (pooled VC)", "noreg": "No reg.",
         "sigreg": "SIGReg", "svreg": "SVReg", "input": "Input statistics (no encoder)"}


def name(method: str, epoch: int | None, seed: int) -> str:
    return f"{method}-seed{seed}" if method == "random_init" else f"{method}-ep{epoch}-seed{seed}"


def reference_npz(method: str, epoch: int | None, seed: int) -> str:
    """File name of the same checkpoint's export_npz.py export (scripts/epoch_curve.py / run_pipeline.py naming)."""
    if method == "random_init":
        return f"random_init-seed{seed}.npz"
    if seed:
        return f"{method}-ep{epoch}-local-seed{seed}.npz"
    return f"{method}-seed0.npz" if epoch == FINAL_EPOCH else f"{method}-ep{epoch}-seed0.npz"


def readout(data: dict, which: str) -> dict:
    """data from load_train_val with X = [mean | std] -> the same dict with X restricted to one readout."""
    half = data["X_train"].shape[1] // 2
    cols = {"gap": slice(0, half), "std only": slice(half, None), "mean+std": slice(None)}[which]
    return {**data, "X_train": data["X_train"][:, cols], "X_val": data["X_val"][:, cols]}


def check_gap(data: dict, ref: Path) -> None:
    """Assert the gap half equals the export_npz.py export of the same checkpoint, train and val."""
    with np.load(ref) as old:
        for s in ("train", "val"):
            assert np.array_equal(old[f"ids_{s}"].astype(str), data[f"ids_{s}"]), f"{ref.name}: ids_{s} differ"
            assert np.array_equal(old[f"X_{s}"].astype(np.float64), readout(data, "gap")[f"X_{s}"]), f"{ref.name}: X_{s} differs"


def score(data: dict) -> dict:
    """-> {probe: {alpha, zeta, mean, setting}, mean}: score.py's val probes."""
    X, y, _ = standardized(data)
    probes = fit_probes(X, y)
    out = {p: {"alpha": float(v["val_mse"][0]), "zeta": float(v["val_mse"][1]), "mean": float(v["val_mse"].mean()),
               "setting": float(v["setting"])} for p, v in probes.items()}
    out["mean"] = (out["linear"]["mean"] + out["knn"]["mean"]) / 2
    return out


def oof(data: dict) -> dict:
    """Train out-of-fold MSE per probe and target (A2's GroupKFold by trajectory, settings chosen on val)."""
    X, y, _ = standardized(data)
    probes = fit_probes(X, y)
    groups = trajectory_of(data["ids_train"])
    out = {}
    for p, v in probes.items():
        m = ((oof_predictions(v["model"], data["X_train"], y["train"], groups) - y["train"]) ** 2).mean(axis=0)
        out[p] = {"alpha": float(m[0]), "zeta": float(m[1]), "mean": float(m.mean())}
    out["mean"] = (out["linear"]["mean"] + out["knn"]["mean"]) / 2
    return out


def tree(data: dict) -> dict:
    """Standardized train variance tree shares (combination, trajectory, window)."""
    traj = trajectory_of(data["ids_train"])
    combo = np.array([f"{a:g},{z:g}" for a, z in data["y_train"]])
    t = variance_tree(data["X_train"], traj, combo, standardize_with=data["X_train"])
    return {k: t[f"share_{k}"] for k in ("combo", "traj", "window")}


def load(stats: Path, refs: list[Path], method: str, epoch: int | None, seed: int) -> dict | None:
    path = stats / f"{name(method, epoch, seed)}_mean_std.npz"
    if not path.exists():
        return None
    data = load_train_val(path)
    ref = next((d / reference_npz(method, epoch, seed) for d in refs if (d / reference_npz(method, epoch, seed)).exists()), None)
    if ref is not None:
        check_gap(data, ref)
    data["gap_checked_against"] = ref.name if ref else None
    return data


def fmt(s: dict) -> str:
    lin, knn = s["linear"], s["knn"]
    return (f"{lin['alpha']:.4f} | {lin['zeta']:.4f} | {lin['mean']:.4f} | {knn['alpha']:.4f} | {knn['zeta']:.4f} | "
            f"{knn['mean']:.4f} | **{s['mean']:.4f}**")


def agg(scores: list[dict]) -> str:
    """mean +- std (ddof=1) over seeds of every column of fmt."""
    cols = [[s["linear"]["alpha"], s["linear"]["zeta"], s["linear"]["mean"], s["knn"]["alpha"], s["knn"]["zeta"],
             s["knn"]["mean"], s["mean"]] for s in scores]
    a = np.array(cols)
    cells = [f"{m:.4f} +- {sd:.4f}" for m, sd in zip(a.mean(axis=0), a.std(axis=0, ddof=1))]
    cells[-1] = f"**{cells[-1]}**"
    return " | ".join(cells)


HEAD = "| linear α | linear ζ | linear | kNN α | kNN ζ | kNN | val mean |"


def section(res: dict) -> list[str]:
    s = res["scores"]
    L = [SECTION, "", "Written by `scripts/readout_controls.py` from one pass of `scripts/export_stats.py` (train and val "
         "only, fp32, eval mode, no input noise; no tokens saved). Every score is score.py's linear / kNN probe on val, "
         "z-scored labels, settings chosen on val. Readouts of the 128 x 14 x 14 feature map: gap = per-channel spatial "
         "mean (the submission's readout), mean+std = mean and population std per channel (d = 256), std only = the std "
         f"half (d = 128). The gap half of every encoder with an earlier `export_npz.py` export is asserted "
         f"bit-identical to it ({res['n_gap_checked']} encoders checked). mean +- sample std over seeds.", "",
         "### 1. Seeds 0-2", "", "| encoder | readout | seed " + HEAD, "|" + "---|" * 10]
    for key in ("random_init", "vicreg", "pooledvc-s4"):
        for r in READOUTS:
            rows = []
            for k in SEEDS:
                n = name(key, FROZEN.get(key), k)
                if n in s:
                    rows.append(s[n][r])
                    L.append(f"| {NAMES[key]}{'' if key == 'random_init' else f' ep {FROZEN[key]}'} | {r} | {k} | {fmt(s[n][r])} |")
            if len(rows) > 1:
                L.append(f"| **{NAMES[key]}** | **{r}** | mean +- std | {agg(rows)} |")
    L += ["", "Random init seeds are three different initializations of the untrained encoder; trained seeds are the "
          "three training runs.", "", "### 2. Other methods, seed 0, best epochs", "",
          "| encoder | readout " + HEAD, "|" + "---|" * 9]
    for key, e in OTHERS.items():
        for r in READOUTS:
            L.append(f"| {NAMES[key]} ep {e} | {r} | {fmt(s[name(key, e, 0)][r])} |")
    L += ["", "### 3. Over training (val mean; linear and kNN in `results/readout_controls/epoch_series.csv`)", "",
          "| method | epoch | seeds | gap | mean+std | std only |", "|---|---|---|---|---|---|"]
    for key in ("pooledvc-s4", "vicreg"):
        for e in EPOCHS:
            got = [s[n] for k in SEEDS if (n := name(key, e, k)) in s]
            cell = (lambda r: "-" if not got else f"{np.mean([g[r]['mean'] for g in got]):.4f}" +
                    (f" +- {np.std([g[r]['mean'] for g in got], ddof=1):.4f}" if len(got) > 1 else ""))
            L.append(f"| {NAMES[key]} | {e} | {len(got)} | {cell('gap')} | {cell('mean+std')} | {cell('std only')} |")
    L += ["", "Figure: `results/figures_v3/readout_vs_epoch.png` (random-init values, mean over its three "
          "initializations, as gray lines).", "", "### 4. No encoder: statistics of the input tensor", "",
          "Per (field channel, frame) spatial mean and std of the encoder input (after our normalization), 11 x 4 = 44 "
          "pairs: gap = the 44 means, std only = the 44 stds, mean+std = 88-d.", "",
          "| features | readout | d " + HEAD, "|" + "---|" * 10]
    for r in READOUTS:
        L.append(f"| {NAMES['input']} | {r} | {res['dims']['input'][r]} | {fmt(s['input'][r])} |")
    L += ["", "### 5. Train out-of-fold (5-fold GroupKFold by trajectory, settings chosen on val)", "",
          "| encoder | readout " + HEAD.replace("val mean", "OOF mean") + " val mean |", "|" + "---|" * 10]
    for n, (r, o) in res["oof_rows"]:
        L.append(f"| {n} | {r} | {fmt(o)} | {o['val_mean']:.4f} |")
    L += ["", "### 6. Variance tree of each readout (train, standardized)", "",
          "| encoder | readout | d | combo | traj | window |", "|---|---|---|---|---|---|"]
    for n, r, d, t in res["tree_rows"]:
        L.append(f"| {n} | {r} | {d} | {t['combo']:.3f} | {t['traj']:.3f} | {t['window']:.3f} |")
    return L


def plot_epoch_series(scores: dict) -> None:
    """scores: {name: {readout: score}} -> results/figures_v3/readout_vs_epoch.*: the epoch series of Ours and VICReg
    (the seeds that have every epoch: seed 0), random-init means over its three initializations as references."""
    panels = {m: {r: {k: ([e for e in EPOCHS if name(m, e, k) in scores], [scores[name(m, e, k)][r]["mean"] for e in EPOCHS
                                                                           if name(m, e, k) in scores])
                      for k in SEEDS if name(m, EPOCHS[0], k) in scores} for r in READOUTS} for m in FROZEN}
    seeds = sorted({k for readouts in panels.values() for curves in readouts.values() for k in curves})
    refs = {r: float(np.mean([scores[f"random_init-seed{k}"][r]["mean"] for k in SEEDS])) for r in READOUTS}
    note = "seed " + ", ".join(map(str, seeds))
    plot_readout_vs_epoch(panels, refs, FIGURE, ylabel="val MSE, mean of linear and kNN", title_note=note,
                          titles={m: NAMES[m] for m in FROZEN})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", type=Path, default=REPO / "embeddings" / "stats")
    ap.add_argument("--embeddings", nargs="+", type=Path, default=[REPO / "embeddings"])
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the figure from results/readout_controls.json (no exports, no probes)")
    args = ap.parse_args()
    if args.plot_only:
        plot_epoch_series(json.loads(JSON_OUT.read_text())["scores"])
        return

    wanted = [("input", None, 0)] + [("random_init", None, k) for k in SEEDS]
    wanted += [(m, e, 0) for m, e in OTHERS.items()]
    wanted += [(m, e, k) for m in FROZEN for e in EPOCHS for k in SEEDS]
    scores, dims, data_of, checked = {}, {}, {}, 0
    for method, epoch, seed in wanted:
        if method == "input":
            path = args.stats / "input_mean_std.npz"
            data, n = load_train_val(path), "input"
        else:
            data, n = load(args.stats, args.embeddings, method, epoch, seed), name(method, epoch, seed)
            if data is None:
                continue
            checked += data.pop("gap_checked_against") is not None
        data_of[n] = data
        scores[n] = {r: score(readout(data, r)) for r in READOUTS}
        dims[n] = {r: readout(data, r)["X_train"].shape[1] for r in READOUTS}

    oof_rows, tree_rows = [], []
    for key, label in (("random_init-seed0", "Random init"), ("vicreg-ep8-seed0", "VICReg ep 8"),
                       ("pooledvc-s4-ep6-seed0", "Ours ep 6"), ("input", "Input statistics")):
        for r in READOUTS:
            if r != "std only":
                oof_rows.append((label, (r, {**oof(readout(data_of[key], r)), "val_mean": scores[key][r]["mean"]})))
            tree_rows.append((label, r, dims[key][r], tree(readout(data_of[key], r))))

    res = {"scores": scores, "dims": dims, "n_gap_checked": checked, "oof_rows": oof_rows, "tree_rows": tree_rows}
    JSON_OUT.write_text(json.dumps({"scores": scores, "dims": dims, "oof": [[n, r, o] for n, (r, o) in oof_rows],
                                    "variance_tree": [list(t) for t in tree_rows]}, indent=1))
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    with open(CSV_DIR / "epoch_series.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "epoch", "seed", "readout", "linear_alpha", "linear_zeta", "linear", "knn_alpha", "knn_zeta",
                    "knn", "val_mean"])
        for m in FROZEN:
            for e in EPOCHS:
                for k in SEEDS:
                    if (n := name(m, e, k)) in scores:
                        for r in READOUTS:
                            x = scores[n][r]
                            w.writerow([m, e, k, r, *(f"{x[p][t]:.6f}" for p in ("linear", "knn") for t in ("alpha", "zeta", "mean")),
                                        f"{x['mean']:.6f}"])

    plot_epoch_series(scores)

    text = MD.read_text(encoding="utf-8")
    keep = text.split(SECTION, 1)[0].rstrip() + "\n\n"
    MD.write_text(keep + "\n".join(section(res)) + "\n", encoding="utf-8")
    print("\n".join(section(res)))


if __name__ == "__main__":
    main()
