"""scripts/export_stats.py: per-channel spatial mean / std of feature maps and of the input tensor."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_npz import pool  # noqa: E402
from export_stats import input_stats, mean_std  # noqa: E402


def test_mean_half_is_export_npz_gap_and_std_is_population_std() -> None:
    feats = torch.randn(3, 5, 14, 14, dtype=torch.float64)
    out = mean_std(feats)
    torch.testing.assert_close(out[:, :5], pool(feats, "avg"))
    torch.testing.assert_close(out[:, 5:], feats.flatten(2).std(dim=2, unbiased=False))


def test_input_stats_are_per_channel_and_frame() -> None:
    context = torch.randn(2, 11, 4, 8, 8, dtype=torch.float64)   # (B, C, T, H, W)
    out = input_stats(context)
    assert out.shape == (2, 88)
    torch.testing.assert_close(out[:, 4 * 3 + 2], context[:, 3, 2].mean(dim=(1, 2)))           # channel 3, frame 2
    torch.testing.assert_close(out[:, 44 + 4 * 3 + 2], context[:, 3, 2].std(dim=(1, 2), unbiased=False))


def test_readout_vs_epoch_plot_writes_files(tmp_path) -> None:
    from analysis.plots import plot_readout_vs_epoch
    one = {0: ([2, 4, 6], [0.3, 0.2, 0.25])}
    three = {0: ([2, 4, 6], [0.3, 0.2, 0.25]), 1: ([2, 4, 6], [0.32, 0.22, 0.2]), 2: ([2, 4, 6], [0.28, 0.21, 0.3])}
    paths = plot_readout_vs_epoch({"pooledvc-s4": {"gap": three, "std only": three}, "vicreg": {"gap": one, "mean+std": one}},
                                  {"gap": 0.48, "std only": 0.14}, tmp_path / "r", ylabel="val MSE")
    assert all(p.exists() for p in paths)
