"""analysis.collapse.variance_split and analysis.plots.plot_variance_split."""
import numpy as np
import pytest

from analysis.collapse import between_share, per_dim_std, variance_split
from analysis.plots import plot_variance_split, plot_variance_split_slides


def test_variance_split_is_the_law_of_total_variance() -> None:
    rng = np.random.default_rng(0)
    tokens = rng.normal(size=(50, 16, 8)) + rng.normal(size=(50, 1, 8))   # (N, P, d): per-sample offsets
    pooled = tokens.mean(axis=1)
    flat = tokens.reshape(-1, 8)
    within, between = variance_split(per_dim_std(pooled), per_dim_std(flat))
    assert between / (within + between) == pytest.approx(between_share(pooled, flat))
    assert within == pytest.approx(tokens.var(axis=1).mean(axis=0).sum())


def test_variance_split_rejects_mismatched_stds() -> None:
    with pytest.raises(ValueError):
        variance_split(np.ones(4), np.ones(5))


def test_variance_split_figure(tmp_path) -> None:
    paths = {"vicreg": ([100.0, 120.0, 130.0], [3.0, 1.0, 0.6]), "pooledvc-s4": ([130.0, 105.0], [20.0, 10.0]),
             "noreg": ([1e-1, 1e-3, 1e-5], [1e-3, 1e-5, 1e-8])}
    best = {"vicreg": (120.0, 1.0), "pooledvc-s4": (105.0, 10.0), "noreg": (1e-3, 1e-5)}
    out = plot_variance_split(paths, tmp_path / "split", labels={"pooledvc-s4": "Ours"}, best=best,
                              reference=(40.0, 0.8), zoom=["vicreg", "pooledvc-s4"])
    assert [p.suffix for p in out] == [".png", ".pdf"] and all(p.stat().st_size > 0 for p in out)


def test_variance_split_slides(tmp_path) -> None:
    paths = {"vicreg": ([130.0, 105.0, 131.0], [3.4, 1.6, 0.69]), "pooledvc-s4": ([131.0, 105.0], [21.0, 10.6])}
    best = {"vicreg": (131.0, 0.69), "pooledvc-s4": (105.0, 10.6)}
    out = plot_variance_split_slides(paths, tmp_path / "split_slides", labels={"pooledvc-s4": "Ours"}, best=best,
                                     reference=(41.7, 0.76))
    assert [p.suffix for p in out] == [".png", ".pdf"] and all(p.stat().st_size > 0 for p in out)
