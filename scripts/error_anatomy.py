"""Error anatomy of the val probes: where does the MSE live? (A2 of docs/report_analysis_spec.md)

Usage: python scripts/error_anatomy.py [--embeddings DIR ...]

For Random init, VICReg ep 8 and Ours ep 6 (seed 0): score.py's linear and kNN probes on the train and val keys of
the exported .npz (scripts/val_probes.py; never the test split), checked against score.py's saved val numbers
(probe.json) to 1e-4. From the per-window val predictions (labels z-scored with train statistics, as score.py):
  1. val MSE per target (alpha, zeta) and probe;
  2. MSE per (alpha, zeta) combination on a 5 x 9 grid: val (at most 16 cells filled), and out-of-fold on train
     (5-fold GroupKFold by trajectory, the probe settings chosen on val, X z-scored with each fold's training rows);
  3. val MSE against the window's start index t0 inside its trajectory (0..73);
  4. trajectory-aggregated val MSE: the per-window predictions of each trajectory averaged, against its label
     (analysis only; the official protocol scores windows).
Writes results/error_anatomy/*.csv, the tables of results/error_anatomy.md (its "Reading" section is written by
hand and kept on a rerun), results/figures_v3/error_map.* and error_vs_time.*.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from analysis.plots import plot_error_grids, plot_error_vs_time
from val_probes import check_against_score, fit_probes, load_train_val, standardized

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "error_anatomy"
TABLE = REPO / "results" / "error_anatomy.md"
FIGURES = REPO / "results" / "figures_v3"
RUNS = {"random_init": ("random_init-seed0.npz", "random_init"), "vicreg-ep8": ("vicreg-ep8-seed0.npz", "vicreg-ep8"),
        "pooledvc-s4-ep6": ("pooledvc-s4-ep6-seed0.npz", "pooledvc-s4-ep6")}   # run: (npz, results folder)
NAMES = {"random_init": "Random init", "vicreg-ep8": "VICReg ep 8", "pooledvc-s4-ep6": "Ours (pooled VC) ep 6"}
SHORT = {"vicreg-ep8": "VICReg ep 8", "pooledvc-s4-ep6": "Ours ep 6"}   # figure panel titles
PROBES = ("linear", "knn")
TARGETS = ("alpha", "zeta")
ALPHAS = (-5.0, -4.0, -3.0, -2.0, -1.0)
ZETAS = (1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0)
N_FOLDS = 5
READING_HEADING = "## Reading"


def trajectory_of(ids: np.ndarray) -> np.ndarray:
    """ids: (N,) "file:object:t0" -> (N,) "file:object"."""
    return np.array([i.rsplit(":", 1)[0] for i in ids])


def start_of(ids: np.ndarray) -> np.ndarray:
    """ids: (N,) "file:object:t0" -> (N,) int t0."""
    return np.array([int(i.rsplit(":", 1)[1]) for i in ids])


def grid(sq_err: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """sq_err: (N, 2) squared errors, labels: (N, 2) raw (alpha, zeta) -> (len(ALPHAS), len(ZETAS), 3): MSE of
    alpha, zeta and their mean per combination, NaN where no window has that label."""
    out = np.full((len(ALPHAS), len(ZETAS), 3), np.nan)
    for i, a in enumerate(ALPHAS):
        for j, z in enumerate(ZETAS):
            rows = (labels[:, 0] == a) & (labels[:, 1] == z)
            if rows.any():
                m = sq_err[rows].mean(axis=0)
                out[i, j] = (*m, m.mean())
    return out


def trajectory_mse(pred: np.ndarray, target: np.ndarray, traj: np.ndarray) -> np.ndarray:
    """pred, target: (N, 2), traj: (N,) -> (2,) MSE over trajectories of the trajectory-mean prediction (every
    trajectory counts once)."""
    groups = np.unique(traj)
    mean_pred = np.array([pred[traj == t].mean(axis=0) for t in groups])
    label = np.array([target[traj == t][0] for t in groups])
    return ((mean_pred - label) ** 2).mean(axis=0)


def oof_predictions(model, X_train: np.ndarray, y_train: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """X_train: (N, d) raw, y_train: (N, 2) standardized -> (N, 2) out-of-fold predictions, GroupKFold by groups,
    X z-scored with each fold's training rows."""
    pred = np.zeros_like(y_train)
    for fit_rows, held_out in GroupKFold(n_splits=N_FOLDS).split(X_train, y_train, groups):
        scaler = StandardScaler().fit(X_train[fit_rows])
        m = clone(model).fit(scaler.transform(X_train[fit_rows]), y_train[fit_rows])
        pred[held_out] = m.predict(scaler.transform(X_train[held_out]))
    return pred


def analyse(run: str, dirs: list[Path]) -> dict:
    npz, folder = RUNS[run]
    path = next(d / npz for d in dirs if (d / npz).exists())
    data = load_train_val(path)
    X, y, _ = standardized(data)
    probes = fit_probes(X, y)
    check_against_score(probes, REPO / "results" / folder / "seed0" / "probe.json")
    traj_val, traj_train = trajectory_of(data["ids_val"]), trajectory_of(data["ids_train"])
    t0 = start_of(data["ids_val"])
    out = {"run": run, "npz": path.name, "probes": {}}
    for name, p in probes.items():
        pred = p["model"].predict(X["val"])
        sq = (pred - y["val"]) ** 2
        oof = oof_predictions(p["model"], data["X_train"], y["train"], traj_train)
        out["probes"][name] = {
            "setting": p["setting"], "val_mse": p["val_mse"],
            "traj_mse": trajectory_mse(pred, y["val"], traj_val),
            "grid_val": grid(sq, data["y_val"]),
            "grid_train_oof": grid((oof - y["train"]) ** 2, data["y_train"]),
            "train_oof_mse": ((oof - y["train"]) ** 2).mean(axis=0),
            "t0": np.unique(t0), "by_t0": np.array([sq[t0 == t].mean(axis=0) for t in np.unique(t0)]),
        }
    return out


def write_csvs(results: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "by_target.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "probe", "setting", "scope", "mse_alpha", "mse_zeta", "mse_mean"])
        for r in results:
            for name, p in r["probes"].items():
                for scope, m in (("val_window", p["val_mse"]), ("val_trajectory_mean", p["traj_mse"]),
                                 ("train_oof_window", p["train_oof_mse"])):
                    w.writerow([r["run"], name, p["setting"], scope, *(f"{v:.6f}" for v in (*m, m.mean()))])
    for key in ("grid_val", "grid_train_oof"):
        with open(OUT / f"{key}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "probe", "alpha", "zeta", "mse_alpha", "mse_zeta", "mse_mean"])
            for r in results:
                for name, p in r["probes"].items():
                    for i, a in enumerate(ALPHAS):
                        for j, z in enumerate(ZETAS):
                            if not np.isnan(p[key][i, j, 0]):
                                w.writerow([r["run"], name, a, z, *(f"{v:.6f}" for v in p[key][i, j])])
    with open(OUT / "val_by_t0.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "probe", "t0", "mse_alpha", "mse_zeta", "mse_mean"])
        for r in results:
            for name, p in r["probes"].items():
                for t, m in zip(p["t0"], p["by_t0"]):
                    w.writerow([r["run"], name, int(t), *(f"{v:.6f}" for v in (*m, m.mean()))])


def cells(g: np.ndarray, k: int, worst: bool) -> str:
    """g: (5, 9, 3) grid -> the k worst (or best) filled cells by the mean MSE, as "(alpha, zeta) value"."""
    filled = [(g[i, j, 2], ALPHAS[i], ZETAS[j]) for i in range(len(ALPHAS)) for j in range(len(ZETAS))
              if not np.isnan(g[i, j, 2])]
    chosen = sorted(filled, reverse=worst)[:k]
    return ", ".join(f"({a:g}, {z:g}) {v:.3f}" for v, a, z in chosen)


def time_trend(p: dict) -> str:
    """Mean val MSE over the first, middle and last third of the start indices."""
    thirds = np.array_split(np.arange(len(p["t0"])), 3)
    means = [p["by_t0"][idx].mean() for idx in thirds]
    return " / ".join(f"{m:.3f}" for m in means)


def write_table(results: list[dict]) -> None:
    reading = "(not written yet)"
    if TABLE.exists() and READING_HEADING in (text := TABLE.read_text(encoding="utf-8")):
        reading = text.split(READING_HEADING, 1)[1].strip()
    lines = [
        "# Error anatomy of the val probes (A2 of docs/report_analysis_spec.md)", "",
        "Written by `scripts/error_anatomy.py`. Val only for the official-protocol numbers; never test. MSE on labels "
        "z-scored with the train statistics, as `score.py` (so 1.0 = predicting the train mean). The probes are "
        "score.py's (settings chosen on val) and their aggregate val MSE matches score.py's `probe.json` to 1e-4 "
        "(asserted). Seed 0.", "",
        "## 1. Per target and probe", "",
        "| run | probe | setting | val alpha | val zeta | val mean | val, trajectory-mean prediction: alpha / zeta / mean "
        "| train out-of-fold: alpha / zeta / mean |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        for name, p in r["probes"].items():
            v, t, o = p["val_mse"], p["traj_mse"], p["train_oof_mse"]
            lines.append(f"| {NAMES[r['run']]} | {name} | {p['setting']:g} | {v[0]:.4f} | {v[1]:.4f} | {v.mean():.4f} "
                         f"| {t[0]:.4f} / {t[1]:.4f} / {t.mean():.4f} | {o[0]:.4f} / {o[1]:.4f} / {o.mean():.4f} |")
    lines += ["", "Trajectory-mean prediction: the 74 window predictions of each of the 24 val trajectories averaged, "
              "scored once per trajectory (analysis only).", "",
              "## 2. Per (alpha, zeta) combination (mean of the two targets' MSE)", "",
              "Val covers 16 of the 45 combinations; train out-of-fold covers all 45 (5-fold GroupKFold by trajectory, "
              "the val-chosen settings). Grids: `results/error_anatomy/grid_*.csv`, figure "
              "`results/figures_v3/error_map.png` (zeta MSE).", "",
              "| run | probe | split | 3 worst cells (alpha, zeta) MSE | 3 best cells |", "|---|---|---|---|---|"]
    for r in results:
        for name, p in r["probes"].items():
            for key, split in (("grid_val", "val"), ("grid_train_oof", "train OOF")):
                lines.append(f"| {NAMES[r['run']]} | {name} | {split} | {cells(p[key], 3, True)} | {cells(p[key], 3, False)} |")
    lines += ["", "## 3. Against the window's start index t0 (val)", "",
              "Mean val MSE (both targets) over t0 in the first / middle / last third of 0..73 "
              "(`results/error_anatomy/val_by_t0.csv`, figure `results/figures_v3/error_vs_time.png`).", "",
              "| run | linear | kNN |", "|---|---|---|"]
    for r in results:
        lines.append(f"| {NAMES[r['run']]} | {time_trend(r['probes']['linear'])} | {time_trend(r['probes']['knn'])} |")
    lines += ["", READING_HEADING, "", reading, ""]
    TABLE.write_text("\n".join(lines), encoding="utf-8")


def figures(results: list[dict]) -> None:
    shown = [r for r in results if r["run"] != "random_init"]
    rows = {}
    for key, split in (("grid_val", "val"), ("grid_train_oof", "train, out-of-fold")):
        rows[split] = {f"{SHORT[r['run']]}, {'kNN' if name == 'knn' else name}": r["probes"][name][key][:, :, 1]
                       for r in shown for name in PROBES}
    plot_error_grids(rows, ALPHAS, ZETAS, FIGURES / "error_map", title="zeta MSE per (alpha, zeta) combination (gray: no window of that combination in the split)")
    curves = {("kNN" if name == "knn" else name): {r["run"]: (r["probes"][name]["t0"], r["probes"][name]["by_t0"].mean(axis=1))
                                                   for r in results} for name in PROBES}
    plot_error_vs_time(curves, FIGURES / "error_vs_time")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", nargs="+", type=Path, default=[REPO / "embeddings"],
                    help="folders holding the exported .npz files, searched in order")
    args = ap.parse_args()
    results = [analyse(run, args.embeddings) for run in RUNS]
    write_csvs(results)
    write_table(results)
    figures(results)
    print(TABLE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
