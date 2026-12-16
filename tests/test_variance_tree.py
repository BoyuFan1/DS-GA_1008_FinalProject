"""analysis.collapse.variance_tree: nested sum-of-squares decomposition (combination / trajectory / window)."""
import itertools

import numpy as np
import pytest

from analysis.collapse import variance_tree


def nested_ids(n_combo: int, n_traj: int, n_win: int) -> tuple[np.ndarray, np.ndarray]:
    """-> traj_ids, combo_ids: (n_combo * n_traj * n_win,), rows ordered combo, trajectory, window."""
    rows = list(itertools.product(range(n_combo), range(n_traj), range(n_win)))
    return np.array([f"{c}:{t}" for c, t, _ in rows]), np.array([c for c, _, _ in rows])


def test_parts_sum_to_total() -> None:
    rng = np.random.default_rng(0)
    traj, combo = nested_ids(5, 3, 7)
    X = rng.normal(size=(len(traj), 6)) * rng.uniform(0.1, 10, size=6)
    X[:, 0] += combo * 2.0
    for ref in (None, X[::2]):
        tree = variance_tree(X, traj, combo, standardize_with=ref)
        assert tree["ss_combo"] + tree["ss_traj"] + tree["ss_window"] == pytest.approx(tree["ss_total"])
        assert tree["share_combo"] + tree["share_traj"] + tree["share_window"] == pytest.approx(1.0)
        for k in ("ss_total", "ss_combo", "ss_traj", "ss_window"):
            assert tree["per_dim"][k].shape == (6,)
            assert tree["per_dim"][k].sum() == pytest.approx(tree[k])


def test_toy_case_with_known_shares() -> None:
    # 2 combinations at +-3, 2 trajectories at +-2 around each, 2 windows at +-1 around each trajectory: d = 1
    traj, combo = nested_ids(2, 2, 2)
    X = np.array([[3 * (1 - 2 * c) + 2 * (1 - 2 * t) + (1 - 2 * w)]
                  for c, t, w in itertools.product(range(2), repeat=3)], dtype=float)
    tree = variance_tree(X, traj, combo)
    assert (tree["ss_combo"], tree["ss_traj"], tree["ss_window"]) == pytest.approx((72.0, 32.0, 8.0))
    assert tree["share_combo"] == pytest.approx(72 / 112)


def test_standardizing_with_itself_averages_the_per_dimension_shares() -> None:
    rng = np.random.default_rng(1)
    traj, combo = nested_ids(4, 3, 5)
    X = rng.normal(size=(len(traj), 3)) * np.array([100.0, 1.0, 0.01])
    X[:, 2] += combo                                          # a tiny-scale dimension that is all about the combination
    tree = variance_tree(X, traj, combo, standardize_with=X)
    per_dim_share = tree["per_dim"]["ss_combo"] / tree["per_dim"]["ss_total"]
    assert tree["per_dim"]["ss_total"] == pytest.approx(np.full(3, len(X)))
    assert tree["share_combo"] == pytest.approx(per_dim_share.mean())
    raw = variance_tree(X, traj, combo)["share_combo"]     # raw: dominated by the large-scale noise dimension
    assert raw < 0.1 < 0.3 < tree["share_combo"]


def test_constant_reference_dimension_does_not_divide_by_zero() -> None:
    traj, combo = nested_ids(2, 2, 3)
    X = np.ones((len(traj), 2))
    X[:, 1] = np.arange(len(traj))
    tree = variance_tree(X, traj, combo, standardize_with=X)
    assert np.isfinite(tree["ss_total"]) and tree["per_dim"]["ss_total"][0] == 0.0


def test_trajectory_in_two_combinations_is_rejected() -> None:
    traj, combo = nested_ids(2, 1, 2)
    traj[:] = "same"
    with pytest.raises(ValueError):
        variance_tree(np.zeros((len(traj), 1)), traj, combo)


def test_variance_tree_plots_write_png_and_pdf(tmp_path) -> None:
    from analysis.plots import plot_variance_tree_epochs, plot_variance_tree_methods
    shares = {"random_init": {"combo": 0.2, "traj": 0.1, "window": 0.7},
              "vicreg-ep8": {"combo": 0.5, "traj": 0.2, "window": 0.3},
              "pooledvc-s4-ep6": {"combo": 0.4, "traj": 0.2, "window": 0.4}}
    paths = plot_variance_tree_methods(shares, tmp_path / "methods", title="t")
    assert [p.suffix for p in paths] == [".png", ".pdf"] and all(p.exists() for p in paths)
    curve = {0: ([2, 4, 6], [0.3, 0.4, 0.5]), 1: ([2, 4, 6], [0.35, 0.38, 0.52])}
    paths = plot_variance_tree_epochs({"vicreg": curve, "pooledvc-s4": curve}, {"vicreg": curve}, tmp_path / "epochs")
    assert all(p.exists() for p in paths)
