"""Per-channel mean and std of the train split, for the loader's input normalization (dataset.normalize).

Usage: python scripts/channel_stats.py [--dataset active_matter]

Reads every frame of every train trajectory at native resolution, in the loader's channel order
(WellDatasetForJEPA's field schema), accumulates in float64, and writes
physics_jepa/channel_stats/<dataset>.json. Only the train split is read.
"""

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

from physics_jepa.data import CHANNEL_STATS_DIR, WellDatasetForJEPA


def channel_names(ds: WellDatasetForJEPA) -> list[str]:
    """One name per loader channel, e.g. t2_fields/D[0, 1]."""
    names = []
    for path, comp in zip(ds._field_paths, ds._comp_shapes):
        names += [path] if comp == () else [f"{path}{list(idx)}" for idx in np.ndindex(*comp)]
    return names


def accumulate(ds: WellDatasetForJEPA) -> tuple[np.ndarray, np.ndarray, int]:
    """-> per-channel sum (C,), sum of squares (C,), and number of values per channel."""
    s1, s2, n = np.zeros(ds._C_total), np.zeros(ds._C_total), 0
    for file in sorted({file for file, _, _ in ds.index}):
        with h5py.File(ds.data_dir / file, "r") as f:
            for path, dsize, c0 in zip(ds._field_paths, ds._d_sizes, ds._chan_offsets):
                x = f[path][()].astype(np.float64).reshape(-1, dsize)  # (obj * T * H * W, components)
                s1[c0:c0 + dsize] += x.sum(axis=0)
                s2[c0:c0 + dsize] += (x ** 2).sum(axis=0)
            n += len(x)
    return s1, s2, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="active_matter")
    args = ap.parse_args()

    ds = WellDatasetForJEPA(Path(os.environ["THE_WELL_DATA_DIR"]) / args.dataset, num_frames=1, split="train")
    s1, s2, n = accumulate(ds)
    mean = s1 / n
    std = np.sqrt(s2 / n - mean ** 2)
    out = CHANNEL_STATS_DIR / f"{args.dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "dataset": args.dataset, "split": "train", "values_per_channel": n,
        "note": "every frame of every train trajectory, native resolution, before resize and noise",
        "channels": channel_names(ds), "mean": mean.tolist(), "std": std.tolist(),
    }, indent=1))
    for name, m, s in zip(channel_names(ds), mean, std):
        print(f"{name:<26} mean {m:+.6g}  std {s:.6g}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
