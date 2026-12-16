"""score.py's val probes on train and val only, keeping the fitted models (for per-sample predictions).

score.py itself needs all three splits in one .npz; these helpers take train and val arrays, never test. They use
score.py's own settings (PENALTIES, NEIGHBOURS) and selection (score.probe), so the val MSE is the number score.py
prints for the same embeddings; check_against_score asserts that against a saved probe.json (score.py's output).
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

import score

PROBES = {"linear": (lambda p: Ridge(alpha=p), score.PENALTIES), "knn": (lambda k: KNeighborsRegressor(n_neighbors=k),
                                                                        score.NEIGHBOURS)}
TOLERANCE = 1e-4   # probe.json holds score.py's numbers rounded to 4 decimals


def load_train_val(path: Path) -> dict[str, np.ndarray]:
    """Only the train and val keys of an exported .npz: X_<s>: (N_s, d), y_<s>: (N_s, 2), ids_<s>: (N_s,) str."""
    with np.load(path) as data:
        return {f"{k}_{s}": (data[f"{k}_{s}"].astype(str) if k == "ids" else data[f"{k}_{s}"].astype(np.float64))
                for k in ("X", "y", "ids") for s in ("train", "val")}


def standardized(data: dict[str, np.ndarray]) -> tuple[dict, dict, StandardScaler]:
    """-> X, y: {"train": (N_train, .), "val": (N_val, .)} z-scored with train statistics as score.standardize does,
    and the scaler of y (its scale_ converts MSE back to label units)."""
    x_scaler = StandardScaler().fit(data["X_train"])
    y_scaler = StandardScaler().fit(data["y_train"])
    X = {s: x_scaler.transform(data[f"X_{s}"]) for s in ("train", "val")}
    y = {s: y_scaler.transform(data[f"y_{s}"]) for s in ("train", "val")}
    return X, y, y_scaler


def fit_probes(X: dict, y: dict) -> dict[str, dict]:
    """X, y: standardized train / val -> {probe: {"setting", "model", "val_mse": (2,) alpha, zeta}}, the setting
    chosen on val exactly as score.probe chooses it (score.probe is called for the selection and the MSE)."""
    out = {}
    for name, (make, settings) in PROBES.items():
        best, val_mse = score.probe(make, settings, X, y, "val")
        out[name] = {"setting": best, "model": make(best).fit(X["train"], y["train"]), "val_mse": val_mse}
    return out


def check_against_score(probes: dict[str, dict], probe_json: Path) -> None:
    """Assert the val MSE (alpha, zeta, mean) of both probes matches score.py's saved output to TOLERANCE."""
    saved = json.loads(probe_json.read_text())
    for name, p in probes.items():
        ours = {"alpha": p["val_mse"][0], "zeta": p["val_mse"][1], "mean": p["val_mse"].mean()}
        for key, value in ours.items():
            assert abs(value - saved[name][key]) <= TOLERANCE, (
                f"{probe_json}: {name} {key} {value:.6f} vs score.py {saved[name][key]}")
