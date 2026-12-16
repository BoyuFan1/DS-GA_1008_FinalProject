"""scripts/export_readouts.py: the readouts agree with export_npz.py's pooling and with a direct computation."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_readouts import READOUTS, readouts  # noqa: E402
from export_npz import pool  # noqa: E402


def test_gap_and_pool2x2_match_export_npz() -> None:
    feats = torch.randn(3, 5, 14, 14, dtype=torch.float64)   # (B, C, H, W)
    out = readouts(feats)
    assert set(out) == set(READOUTS)
    torch.testing.assert_close(out["gap"], pool(feats, "avg"))
    torch.testing.assert_close(out["pool2x2"], pool(feats, "avg2x2"))
    assert [out[r].shape[1] for r in READOUTS] == [5, 10, 20, 40]


def test_std_readouts_match_direct_computation() -> None:
    feats = torch.randn(2, 3, 4, 6, dtype=torch.float64)
    out = readouts(feats)
    torch.testing.assert_close(out["mean_std"][:, 3:], feats.flatten(2).std(dim=2, unbiased=False))
    top_right = feats[:, :, :2, 3:]                          # quadrant 1 (row 0, column 1), channel-major order
    q_std = out["pool2x2_std"][:, 12:].reshape(2, 3, 4)
    torch.testing.assert_close(q_std[:, :, 1], top_right.flatten(2).std(dim=2, unbiased=False))


def test_time_axis_is_averaged_for_quadrants() -> None:
    feats = torch.randn(2, 3, 2, 4, 4, dtype=torch.float64)  # (B, C, T, H, W)
    out = readouts(feats)
    torch.testing.assert_close(out["pool2x2"], pool(feats, "avg2x2"))
    torch.testing.assert_close(out["gap"], pool(feats, "avg"))
