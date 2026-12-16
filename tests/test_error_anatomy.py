"""scripts/error_anatomy.py helpers, scripts/val_probes.py, and the two error plots."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from error_anatomy import ALPHAS, ZETAS, grid, oof_predictions, start_of, trajectory_mse, trajectory_of  # noqa: E402
from val_probes import check_against_score, fit_probes, standardized  # noqa: E402


def test_ids_split_into_trajectory_and_start() -> None:
    ids = np.array(["a_zeta_1.hdf5:0:0", "a_zeta_1.hdf5:3:73"])
    assert trajectory_of(ids).tolist() == ["a_zeta_1.hdf5:0", "a_zeta_1.hdf5:3"]
    assert start_of(ids).tolist() == [0, 73]


def test_grid_averages_per_combination_and_leaves_empty_cells_nan() -> None:
    labels = np.array([[-5.0, 1.0], [-5.0, 1.0], [-1.0, 17.0]])
    sq = np.array([[1.0, 3.0], [3.0, 5.0], [0.0, 2.0]])
    g = grid(sq, labels)
    assert g.shape == (len(ALPHAS), len(ZETAS), 3)
    assert g[0, 0].tolist() == [2.0, 4.0, 3.0]
    assert g[-1, -1].tolist() == [0.0, 2.0, 1.0]
    assert np.isnan(g).any(axis=2).sum() == len(ALPHAS) * len(ZETAS) - 2


def test_trajectory_mse_scores_each_trajectory_once() -> None:
    pred = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 0.0]])
    target = np.array([[2.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
    traj = np.array(["a", "a", "b"])
    np.testing.assert_allclose(trajectory_mse(pred, target, traj), [0.5, 0.5])   # a: exact on average; b: (1, 1)


def test_oof_predictions_never_see_their_own_group() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), 4)
    X = rng.normal(size=(40, 3))
    y = np.stack([groups * 1.0, -groups * 1.0], axis=1)    # a per-group constant that X does not carry
    X[:, 0] += groups * 100                                 # ... except through a shift learnable across groups
    pred = oof_predictions(Ridge(alpha=1e-6), X, y, groups)
    assert pred.shape == y.shape
    assert np.abs(pred - y).max() < 0.5


def test_fit_probes_matches_score_and_checks_probe_json(tmp_path) -> None:
    rng = np.random.default_rng(0)
    data = {"X_train": rng.normal(size=(200, 4)), "X_val": rng.normal(size=(60, 4)),
            "y_train": rng.normal(size=(200, 2)), "y_val": rng.normal(size=(60, 2))}
    data["y_train"][:, 0] += data["X_train"][:, 0]
    data["y_val"][:, 0] += data["X_val"][:, 0]
    X, y, _ = standardized(data)
    probes = fit_probes(X, y)
    for p in probes.values():
        np.testing.assert_allclose(((p["model"].predict(X["val"]) - y["val"]) ** 2).mean(axis=0), p["val_mse"])
    saved = {n: {"alpha": round(float(p["val_mse"][0]), 4), "zeta": round(float(p["val_mse"][1]), 4),
                 "mean": round(float(p["val_mse"].mean()), 4)} for n, p in probes.items()}
    (tmp_path / "probe.json").write_text(json.dumps(saved))
    check_against_score(probes, tmp_path / "probe.json")
    saved["knn"]["mean"] += 0.01
    (tmp_path / "probe.json").write_text(json.dumps(saved))
    with pytest.raises(AssertionError):
        check_against_score(probes, tmp_path / "probe.json")


def test_error_plots_write_png_and_pdf(tmp_path) -> None:
    from analysis.plots import plot_error_grids, plot_error_vs_time
    g = np.full((5, 9), np.nan)
    g[0, 0], g[2, 3] = 0.1, 0.9
    paths = plot_error_grids({"val": {"A": g, "B": g}, "train": {"A": g, "B": g}}, ALPHAS, ZETAS, tmp_path / "grid", title="t")
    assert all(p.exists() for p in paths)
    t = np.arange(74)
    paths = plot_error_vs_time({"linear": {"vicreg-ep8": (t, t * 0.01)}, "kNN": {"vicreg-ep8": (t, t * 0.02)}},
                               tmp_path / "time")
    assert all(p.exists() for p in paths)
