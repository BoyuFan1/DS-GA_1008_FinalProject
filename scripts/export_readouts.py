"""Export frozen-encoder embeddings of train and val with several readouts of the feature map (readout ablation).

Usage:
  python scripts/export_readouts.py --config <run>/config.yaml --ckpt <run>/ConvEncoder_7.pth --out-dir <dir> --name vicreg-ep8-seed0
  python scripts/export_readouts.py --config configs/vicreg.yaml --random-init --seed 0 --out-dir <dir> --name random_init-seed0

Same encoder, data and settings as scripts/export_npz.py (eval mode, fp32, deterministic, no input noise), but only
the train and val splits are read: this script never touches the test split. For each readout it writes
<out-dir>/<name>_<readout>.npz with X_<s>: (N_s, d), y_<s>: (N_s, 2), ids_<s>, num_frames for s in train, val.
Readouts of the feature map F: (C, H, W) (time averaged first if the map has a time axis):
  gap          mean over the H*W positions                          d = C      (= export_npz.py --pool avg)
  mean_std     per-channel mean and std over the positions          d = 2C
  pool2x2      mean over each 2 x 2 quadrant                        d = 4C     (= export_npz.py --pool avg2x2)
  pool2x2_std  pool2x2 and the std over each quadrant               d = 8C
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from physics_jepa.data import seed_worker
from physics_jepa.run_utils import git_info, seed_everything
from export_npz import build_encoder, dataset_for, load_cfg, pool

SPLITS = ("train", "val")
READOUTS = ("gap", "mean_std", "pool2x2", "pool2x2_std")


def quadrants(feats: torch.Tensor) -> torch.Tensor:
    """feats: (B, C, H, W) with even H, W -> (B, C, 4, H/2 * W/2), the positions of each 2 x 2 quadrant."""
    B, C, H, W = feats.shape
    assert H % 2 == 0 and W % 2 == 0, f"feature map {H} x {W} does not split into 2 x 2 equal blocks"
    blocks = feats.reshape(B, C, 2, H // 2, 2, W // 2).permute(0, 1, 2, 4, 3, 5)  # (B, C, 2, 2, H/2, W/2)
    return blocks.reshape(B, C, 4, -1)


def readouts(feats: torch.Tensor) -> dict[str, torch.Tensor]:
    """feats: (B, C, *spatial) -> {readout: (B, d)} for every name in READOUTS (std: population, over positions)."""
    flat = feats.flatten(2)                                   # (B, C, P)
    mean, std = flat.mean(dim=2), flat.std(dim=2, unbiased=False)
    maps = feats.mean(dim=2) if feats.dim() == 5 else feats   # (B, C, H, W)
    q = quadrants(maps)                                       # (B, C, 4, P/4)
    q_mean = q.mean(dim=3).flatten(1)                         # (B, 4C), channel-major as adaptive_avg_pool2d
    q_std = q.std(dim=3, unbiased=False).flatten(1)           # (B, 4C)
    return {"gap": mean, "mean_std": torch.cat([mean, std], dim=1), "pool2x2": q_mean,
            "pool2x2_std": torch.cat([q_mean, q_std], dim=1)}


@torch.no_grad()
def embed(encoder: torch.nn.Module, ds, batch_size: int, num_workers: int) -> dict[str, np.ndarray]:
    """-> X_<readout>: (N, d) float32 for each readout, y: (N, 2) float32 (alpha, zeta), ids: (N,) str."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
                        worker_init_fn=partial(seed_worker, rank_offset=0))
    parts: dict[str, list[torch.Tensor]] = {r: [] for r in READOUTS}
    y = []
    for batch in loader:
        feats = encoder(batch["context"].cuda(non_blocking=True)).float()  # (B, C, *spatial)
        for name, value in readouts(feats).items():
            parts[name].append(value.cpu())
        y.append(batch["physical_params"].float())
    out = {f"X_{r}": torch.cat(v).numpy() for r, v in parts.items()}
    out.update(y=torch.cat(y).numpy(), ids=np.array([f"{file}:{obj}:{t0}" for file, obj, t0 in ds.index]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, help="last.pt or ConvEncoder_*.pth")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random initialization")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", required=True, help="file stem, e.g. vicreg-ep8-seed0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()
    if (args.ckpt is None) == (not args.random_init):
        ap.error("give exactly one of --ckpt and --random-init")

    seed_everything(args.seed, deterministic=True)
    cfg = load_cfg(args.config)
    encoder = build_encoder(cfg, args.ckpt)
    per_split = {s: embed(encoder, dataset_for(cfg, s), args.batch_size, args.num_workers) for s in SPLITS}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shapes = {}
    for r in READOUTS:
        arrays = {"num_frames": np.int64(cfg.dataset.num_frames)}
        for s, out in per_split.items():
            arrays.update({f"X_{s}": out[f"X_{r}"], f"y_{s}": out["y"], f"ids_{s}": out["ids"]})
        np.savez(args.out_dir / f"{args.name}_{r}.npz", **arrays)
        shapes[r] = {s: list(per_split[s][f"X_{r}"].shape) for s in SPLITS}
    (args.out_dir / f"{args.name}.json").write_text(json.dumps({
        "config": str(args.config), "ckpt": str(args.ckpt) if args.ckpt else None,
        "random_init_seed": args.seed if args.random_init else None, "readouts": list(READOUTS),
        "splits": list(SPLITS), "precision": "fp32", "shapes": shapes, **git_info(),
    }, indent=2))
    print(f"wrote {args.out_dir / args.name}_*.npz {shapes}")


if __name__ == "__main__":
    main()
