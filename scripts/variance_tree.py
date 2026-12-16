"""Variance tree of the pooled embeddings: how much of their spread is about the labels (A1 of
docs/report_analysis_spec.md). Val and train only; this script never reads the test split.

Usage: python scripts/variance_tree.py [--embeddings DIR ...]

For every checkpoint below, reads X / y / ids of train and val from its exported .npz (scripts/export_npz.py; only
those keys are loaded) and splits the sum of squares of the pooled vectors with analysis.collapse.variance_tree into
between parameter combinations, between trajectories of one combination, and between windows of one trajectory,
raw and z-scored with the train statistics (the space the probes see). trajectory = "file:object" of the id,
combination = the (alpha, zeta) label.
  best-epoch set (seed 0): Random init, No reg. ep 8, VICReg ep 8, SIGReg ep 10, SVReg ep 15, Ours ep 6
  epoch series: Ours and VICReg, seeds 0, 1, 2, epochs 2, 4, ..., 14, 15 (the epochs scripts/epoch_curve.py exported)
Writes results/variance_tree/<method>_seed<k>_ep<E>.json (shares, sums of squares, per-dimension shares),
the tables of results/variance_tree.md under its prediction section, and results/figures_v3/variance_tree_*.
Next to each row: between_share of the per-position val tokens and the val probes, from the checkpoint's results
folder (probe.json, collapse.json of scripts/run_pipeline.py / epoch_curve.py).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.collapse import variance_tree
from analysis.plots import plot_variance_tree_epochs, plot_variance_tree_methods

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "variance_tree"
TABLE = REPO / "results" / "variance_tree.md"
FIGURES = REPO / "results" / "figures_v3"
SPLITS = ("train", "val")
FINAL_EPOCH = 15
BEST_SET = (("random_init", 0), ("noreg", 8), ("vicreg", 8), ("sigreg", 10), ("svreg", 15), ("pooledvc-s4", 6))
SERIES_METHODS = ("pooledvc-s4", "vicreg")
SERIES_EPOCHS = (2, 4, 6, 8, 10, 12, 14, 15)
SEEDS = (0, 1, 2)
NAMES = {"pooledvc-s4": "Ours (pooled VC)", "vicreg": "VICReg", "sigreg": "SIGReg", "svreg": "SVReg",
         "noreg": "No reg.", "random_init": "Random init"}
PREDICTION_END = "The table, the figures and the verdict follow"   # start of the prediction section's last line
VERDICT_HEADING = "## Verdict"     # the verdict is written by hand after reading the table; a rerun keeps it
VERDICT_PLACEHOLDER = "(not written yet)"


def stem(method: str, epoch: int, seed: int) -> str:
    """Run name used by export_npz.py / epoch_curve.py: seed 0 local, seeds >= 1 with the suffix "-local";
    the final epoch of seed 0 and the random init carry no epoch."""
    if method == "random_init":
        return "random_init"
    suffix = "-local" if seed else ""
    return method if epoch == FINAL_EPOCH and not suffix else f"{method}-ep{epoch}{suffix}"


def find_npz(method: str, epoch: int, seed: int, dirs: list[Path]) -> Path:
    name = f"{stem(method, epoch, seed)}-seed{seed}.npz"
    for d in dirs:
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"{name} in none of {[str(d) for d in dirs]}")


def side_numbers(method: str, epoch: int, seed: int) -> dict:
    """Val probes (linear / kNN mean) and between_share of the val tokens from the checkpoint's results folder."""
    folder = REPO / "results" / stem(method, epoch, seed) / f"seed{seed}"
    probe = json.loads((folder / "probe.json").read_text())
    collapse = json.loads((folder / "collapse.json").read_text())
    return {"val_linear": probe["linear"]["mean"], "val_knn": probe["knn"]["mean"],
            "token_between_share": collapse["between_share"], "results_folder": str(folder.relative_to(REPO))}


def load_split(path: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> X: (N, d), trajectory ids (N,) "file:object", combination ids (N,) "alpha,zeta"; only this split's keys."""
    with np.load(path) as data:
        X, y, ids = data[f"X_{split}"], data[f"y_{split}"], data[f"ids_{split}"]
    traj = np.array([i.rsplit(":", 1)[0] for i in ids.astype(str)])
    combo = np.array([f"{a:g},{z:g}" for a, z in y])
    return X, traj, combo


def summarize(tree: dict) -> dict:
    """variance_tree output -> json-ready dict with the per-dimension shares (d rows) instead of the raw arrays."""
    per_dim = tree["per_dim"]
    total = np.where(per_dim["ss_total"] > 0, per_dim["ss_total"], np.nan)
    out = {k: v for k, v in tree.items() if k != "per_dim"}
    out["per_dim_share"] = {p: (per_dim[f"ss_{p}"] / total).tolist() for p in ("combo", "traj", "window")}
    return out


def analyse(method: str, epoch: int, seed: int, dirs: list[Path]) -> dict:
    """Variance tree of one checkpoint, train and val, raw and standardized (train statistics)."""
    path = find_npz(method, epoch, seed, dirs)
    data = {s: load_split(path, s) for s in SPLITS}
    X_train = data["train"][0]
    result = {"method": method, "epoch": epoch, "seed": seed, "npz": path.name, **side_numbers(method, epoch, seed)}
    for s, (X, traj, combo) in data.items():
        result[s] = {"raw": summarize(variance_tree(X, traj, combo)),
                     "standardized": summarize(variance_tree(X, traj, combo, standardize_with=X_train)),
                     "n_trajectories": len(set(traj)), "n_combinations": len(set(combo)),
                     "n_combinations_with_2plus_trajectories":
                         int(sum(len(set(traj[combo == c])) >= 2 for c in set(combo)))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{method}_seed{seed}_ep{epoch}.json").write_text(json.dumps(result, indent=1))
    return result


def shares(r: dict, split: str, space: str) -> tuple[float, float, float]:
    t = r[split][space]
    return t["share_combo"], t["share_traj"], t["share_window"]


def row(r: dict, cells: list[float]) -> str:
    return (f"| {NAMES[r['method']]} | {r['epoch']} | {r['seed']} | " + " | ".join(f"{c:.3f}" for c in cells)
            + f" | {r['token_between_share']:.4f} | {r['val_linear']:.4f} | {r['val_knn']:.4f} |")


def train_table(results: list[dict]) -> list[str]:
    head = ["| method | epoch | seed | combo raw | traj raw | window raw | combo std | traj std | window std "
            "| token between share (val) | val linear | val kNN |", "|" + "---|" * 12]
    return head + [row(r, [*shares(r, "train", "raw"), *shares(r, "train", "standardized")]) for r in results]


def val_table(results: list[dict]) -> list[str]:
    head = ["| method | epoch | seed | combo std | traj std | window std | between traj std (combo + traj) "
            "| token between share (val) | val linear | val kNN |", "|" + "---|" * 10]
    out = []
    for r in results:
        c, t, w = shares(r, "val", "standardized")
        out.append(row(r, [c, t, w, c + t]))
    return head + out


def series_table(series: dict[tuple[str, int], list[dict]]) -> list[str]:
    """Standardized train combination share and val kNN per epoch: one column per seed, then mean +- std."""
    head = ["| method | epoch | combo std, seed 0 / 1 / 2 | mean +- std | val kNN, seed 0 / 1 / 2 | mean +- std |",
            "|---|---|---|---|---|---|"]
    out = []
    for method in SERIES_METHODS:
        for epoch in SERIES_EPOCHS:
            rs = [r for s in SEEDS for r in series[(method, s)] if r["epoch"] == epoch]
            combo = np.array([shares(r, "train", "standardized")[0] for r in rs])
            knn = np.array([r["val_knn"] for r in rs])
            sd = (lambda v: f" +- {v.std(ddof=1):.3f}" if len(v) > 1 else "")
            out.append(f"| {NAMES[method]} | {epoch} | {' / '.join(f'{v:.3f}' for v in combo)} | "
                       f"{combo.mean():.3f}{sd(combo)} | {' / '.join(f'{v:.4f}' for v in knn)} | {knn.mean():.4f}{sd(knn)} |")
    return head + out


def verdict_facts(series: dict[tuple[str, int], list[dict]]) -> list[str]:
    """Standardized train combination share at epoch 6 and 15 per method and seed (the prediction's test)."""
    out = ["| method | seed | combo std ep 6 | combo std ep 15 | change |", "|---|---|---|---|---|"]
    for method in SERIES_METHODS:
        for s in SEEDS:
            by_epoch = {r["epoch"]: shares(r, "train", "standardized")[0] for r in series[(method, s)]}
            out.append(f"| {NAMES[method]} | {s} | {by_epoch[6]:.3f} | {by_epoch[15]:.3f} | "
                       f"{by_epoch[15] - by_epoch[6]:+.3f} |")
    return out


def write_table(best: list[dict], series: dict[tuple[str, int], list[dict]]) -> None:
    """Keep the committed prediction section of results/variance_tree.md, replace everything after it."""
    text = TABLE.read_text(encoding="utf-8")
    keep = text[:text.index("\n", text.index(PREDICTION_END)) + 1]   # through the prediction section's last line
    verdict = text.split(VERDICT_HEADING, 1)[1].strip() if VERDICT_HEADING in text else VERDICT_PLACEHOLDER
    all_series = [r for m in SERIES_METHODS for s in SEEDS for r in series[(m, s)]]
    lines = [
        "", "Written by `scripts/variance_tree.py` (val and train only, never test). Shares of the sum of squares of the "
        "pooled vectors: combo = between (alpha, zeta) combinations, traj = between trajectories of one combination, "
        "window = between windows of one trajectory (time evolution). raw = as exported; std = z-scored per dimension "
        "with the train mean and std, the space of the probes (on train, the mean over dimensions of the "
        "per-dimension shares). token between share = between-window share of the per-position val variance "
        "(`collapse.json`); val linear / kNN = `probe.json`. Per-checkpoint JSON with the 128 per-dimension shares: "
        "`results/variance_tree/`.", "",
        "## Train (175 trajectories, 45 combinations)", "", "### Best-epoch set, seed 0", "", *train_table(best), "",
        "### Epoch series, Ours and VICReg, seeds 0-2", "", *train_table(all_series), "",
        "### Standardized combination share and val kNN per epoch", "", *series_table(series), "",
        "## Val (24 trajectories, 16 combinations, 7 of them with 2 or more trajectories)", "",
        "Nine val combinations have one trajectory, so their between-trajectory part is 0 by construction and the val "
        "combo share also holds trajectory-to-trajectory differences. The column between traj = combo + traj does not "
        "depend on that split.", "", "### Best-epoch set, seed 0", "", *val_table(best), "",
        "### Epoch series, Ours and VICReg, seeds 0-2", "", *val_table(all_series), "",
        "## Prediction check: standardized train combination share, epoch 6 vs epoch 15", "", *verdict_facts(series), "",
        VERDICT_HEADING, "", verdict, "",
    ]
    TABLE.write_text(keep + "\n".join(lines), encoding="utf-8")


def figures(best: list[dict], series: dict[tuple[str, int], list[dict]]) -> None:
    names = {"random_init": "random_init", "pooledvc-s4": "pooledvc-s4-ep6"}
    bars = {names.get(r["method"], f"{r['method']}-ep{r['epoch']}"):
            dict(zip(("combo", "traj", "window"), shares(r, "train", "standardized"))) for r in best}
    plot_variance_tree_methods(bars, FIGURES / "variance_tree_methods",
                               title="Train embeddings at each method's best epoch (standardized)")
    curves = {m: {s: ([r["epoch"] for r in series[(m, s)]], [shares(r, "train", "standardized")[0] for r in series[(m, s)]])
                  for s in SEEDS} for m in SERIES_METHODS}
    knn = {m: {s: ([r["epoch"] for r in series[(m, s)]], [r["val_knn"] for r in series[(m, s)]]) for s in SEEDS}
           for m in SERIES_METHODS}
    plot_variance_tree_epochs(curves, knn, FIGURES / "variance_tree_epochs",
                              labels={m: NAMES[m] for m in SERIES_METHODS})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", nargs="+", type=Path, default=[REPO / "embeddings"],
                    help="folders holding the exported .npz files, searched in order")
    args = ap.parse_args()
    best = [analyse(m, e, 0, args.embeddings) for m, e in BEST_SET]
    series = {(m, s): [analyse(m, e, s, args.embeddings) for e in SERIES_EPOCHS] for m in SERIES_METHODS for s in SEEDS}
    write_table(best, series)
    figures(best, series)
    print(TABLE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
