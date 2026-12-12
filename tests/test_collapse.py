"""Known-answer tests for analysis/collapse.py (and a smoke test of analysis/plots.py)."""

import numpy as np
import pytest
import torch

from analysis.collapse import (
    between_share,
    collapse_report,
    pca_2d,
    per_dim_std,
    rankme,
    rankme_from_spectrum,
    singular_spectrum,
    variance_share,
)
from analysis.plots import plot_dim_std, plot_spectrum, run_styles


def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def low_rank(n: int, d: int, k: int) -> np.ndarray:
    """(n, d) matrix of rank exactly k, with a non-zero column mean."""
    g = rng()
    return g.normal(size=(n, k)) @ g.normal(size=(k, d)) + g.normal(size=d)


def test_rankme_of_known_spectra() -> None:
    assert rankme_from_spectrum(np.ones(7)) == pytest.approx(7.0)
    assert rankme_from_spectrum(np.array([3.0, 3.0, 0.0, 0.0])) == pytest.approx(2.0)
    assert rankme_from_spectrum(np.array([5.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert rankme_from_spectrum(np.zeros(4)) == 1.0


def test_isotropic_gaussian_is_not_collapsed() -> None:
    n, d = 20_000, 64
    Z = rng().normal(size=(n, d))
    r = collapse_report(Z)
    assert 0.97 * d < r["rankme"] <= d
    assert np.allclose(r["per_dim_std"], 1.0, atol=0.03)
    assert r["n_dead_dims"] == 0
    assert r["var_top1"] == pytest.approx(1 / d, rel=0.15)
    assert r["var_top10"] == pytest.approx(10 / d, rel=0.15)


@pytest.mark.parametrize("n, d, k", [(500, 64, 5), (40, 64, 3), (1000, 16, 1)])
def test_exact_rank_k(n: int, d: int, k: int) -> None:
    Z = low_rank(n, d, k)
    s = singular_spectrum(Z)
    assert s.shape == (min(n, d),)
    assert np.all(np.diff(s) <= 0)
    assert np.all(s[:k] > 0)
    assert np.all(s[k:] <= 1e-10 * s[0])
    assert rankme(Z) <= k + 1e-6
    assert variance_share(s, k) == pytest.approx(1.0)


def test_rank_one_is_rankme_one() -> None:
    r = collapse_report(low_rank(300, 32, 1))
    assert r["rankme"] == pytest.approx(1.0, abs=1e-6)
    assert r["var_top1"] == pytest.approx(1.0)


@pytest.mark.parametrize("value", [0.0, 0.1, -3.7, 1e4])
def test_constant_matrix_is_fully_collapsed(value: float) -> None:
    n, d = 1000, 64
    Z = np.full((n, d), value) + np.arange(d) * 0.37
    r = collapse_report(Z)
    assert r["rankme"] == 1.0
    assert np.all(r["spectrum"] == 0.0)
    assert np.all(r["per_dim_std"] == 0.0)
    assert r["n_dead_dims"] == d
    assert r["var_top1"] == 1.0


def test_per_dim_std_and_dead_dims() -> None:
    scales = np.array([2.0, 1.0, 0.5, 1e-6, 0.0])
    Z = rng().normal(size=(50_000, 5)) * scales
    std = per_dim_std(Z)
    assert std.shape == (5,)
    assert np.allclose(std[:3], scales[:3], rtol=0.02)
    assert std[4] == 0.0
    assert collapse_report(Z)["n_dead_dims"] == 2


def test_dead_dims_are_scale_free() -> None:
    Z = rng().normal(size=(2000, 8)) * np.array([1, 1, 1, 1, 1, 1, 1e-5, 1e-5])
    assert collapse_report(Z)["n_dead_dims"] == collapse_report(1e-6 * Z)["n_dead_dims"] == 2


def test_absolute_stds_expose_a_uniform_shrink() -> None:
    scales = np.array([4.0, 3.0, 2.0, 1.0, 0.5])
    Z = rng().normal(size=(50_000, 5)) * scales
    r, shrunk = collapse_report(Z), collapse_report(1e-6 * Z)
    assert r["std_max"] == pytest.approx(4.0, rel=0.02)
    assert r["std_median"] == pytest.approx(2.0, rel=0.02)
    assert shrunk["std_median"] == pytest.approx(1e-6 * r["std_median"])
    assert shrunk["n_dead_dims"] == r["n_dead_dims"] == 0


def test_torch_and_numpy_agree() -> None:
    Z = rng().normal(size=(300, 16))
    t = torch.from_numpy(Z).float()
    assert np.allclose(per_dim_std(t), per_dim_std(Z.astype(np.float32)), rtol=1e-6)
    assert rankme(t) == pytest.approx(rankme(Z), rel=1e-4)


@pytest.mark.parametrize("bad", [np.zeros(5), np.zeros((2, 3, 4)), np.array([[1.0, np.nan]])])
def test_rejects_bad_input(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        collapse_report(bad)


def test_plots_write_png_and_pdf(tmp_path) -> None:
    runs = {"vicreg": rng().normal(size=(200, 16)), "noreg": low_rank(200, 16, 2),
            "random_init": np.ones((200, 16))}
    plot_spectrum(runs, tmp_path / "spec")
    plot_dim_std(runs, tmp_path / "std.png")
    for stem in ("spec", "std"):
        for ext in (".png", ".pdf"):
            assert (tmp_path / f"{stem}{ext}").stat().st_size > 0


def test_run_colors_follow_the_run_not_its_position() -> None:
    a = run_styles(["noreg", "mycrit", "vicreg"])
    b = run_styles(["vicreg", "noreg"])
    assert a["vicreg"] == b["vicreg"] and a["noreg"] == b["noreg"]
    assert len({s["color"] for s in a.values()}) == 3


def test_pca_2d_recovers_the_two_main_axes() -> None:
    g = rng()
    n = 4000
    Z = np.zeros((n, 5))
    Z[:, 3] = 3.0 * g.normal(size=n)                  # main axis: dimension 3
    Z[:, 1] = 1.0 * g.normal(size=n)                  # second axis: dimension 1
    Z += 7.0                                          # offset carries no variance
    coords, share = pca_2d(Z)
    assert coords.shape == (n, 2)
    # sample noise tilts the axes slightly, so compare by correlation; the sign convention makes it positive
    assert np.corrcoef(coords[:, 0], Z[:, 3])[0, 1] > 0.999
    assert np.corrcoef(coords[:, 1], Z[:, 1])[0, 1] > 0.999
    np.testing.assert_allclose(share, [0.9, 0.1], atol=0.01)


def test_pca_2d_sign_does_not_depend_on_the_input_sign() -> None:
    Z = low_rank(300, 6, 3)
    np.testing.assert_allclose(pca_2d(Z)[0], pca_2d(-Z)[0] * -1, atol=1e-8)


def test_between_share_is_the_between_sample_part_of_the_total_variance() -> None:
    g = np.random.default_rng(0)
    n, p, d = 50, 9, 4
    means = g.normal(size=(n, 1, d))                                   # (n, 1, d) one mean per sample
    within = g.normal(size=(n, p, d)) * 2.0                            # (n, p, d)
    within -= within.mean(axis=1, keepdims=True)                       # zero mean inside each sample
    for tokens, expected in [(np.repeat(means, p, axis=1), 1.0), (within, 0.0), (means + within, None)]:
        pooled = tokens.mean(axis=1)                                   # (n, d)
        share = between_share(pooled, tokens.reshape(n * p, d))
        if expected is None:  # law of total variance: between / (between + mean within)
            expected = pooled.var(axis=0).sum() / (pooled.var(axis=0).sum() + within.var(axis=1).mean(axis=0).sum())
        assert share == pytest.approx(expected, abs=1e-12)
