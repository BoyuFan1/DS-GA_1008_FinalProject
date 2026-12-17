"""Per-channel spatial mean and std of several frozen encoders' feature maps, and of the encoder input, in one pass
over train and val (A3b of docs/report_analysis_spec.md). Reads the test split only with --splits ... test (the
pre-registered test readouts, results/readout_test_prereg.md); saves no tokens.

Usage:
  python scripts/export_stats.py --data-config configs/vicreg.yaml --out-dir embeddings/stats \
      --encoder vicreg-ep8-seed0=<run>/ConvEncoder_7.pth --encoder random_init-seed1=random:1 --encoder input=input

Each --encoder is NAME=SOURCE: a checkpoint (its run's config.yaml next to it builds the encoder), random:SEED (the
--data-config encoder after seed_everything(SEED), as scripts/export_npz.py --random-init --seed SEED), or input
(no encoder: statistics of the encoder's input tensor itself). Every batch is read once and passed through every
encoder (eval mode, fp32, deterministic, no input noise, the data config's normalization; a run whose dataset
settings differ from the data config is refused). Writes <out-dir>/<NAME>_mean_std.npz with
X_<s>: (N_s, 2C) = [per-channel mean over positions, per-channel population std over positions], y_<s>, ids_<s>,
num_frames for s in --splits (default train, val). The mean half of an encoder equals export_npz.py --pool avg. For input, a channel
is one (field channel, frame) pair: C = 11 x 4 = 44 over the 224 x 224 grid.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from physics_jepa.data import seed_worker
from physics_jepa.run_utils import git_info, seed_everything
from export_npz import build_encoder, dataset_for, load_cfg

SPLITS = ("train", "val")   # default; test only on request (--splits train val test)


def mean_std(feats: torch.Tensor) -> torch.Tensor:
    """feats: (B, C, *spatial) -> (B, 2C): per-channel mean and population std over the spatial positions."""
    flat = feats.flatten(2)
    return torch.cat([flat.mean(dim=2), flat.std(dim=2, unbiased=False)], dim=1)


def input_stats(context: torch.Tensor) -> torch.Tensor:
    """context: (B, C, T, H, W) -> (B, 2 * C * T): mean and std over H x W of every (channel, frame) pair."""
    return mean_std(context.flatten(1, 2))


def build(source: str, data_cfg, data_cfg_path: Path) -> torch.nn.Module | None:
    """NAME=SOURCE's SOURCE -> encoder on the GPU in eval mode, or None for the input statistics."""
    if source == "input":
        return None
    if source.startswith("random:"):
        seed_everything(int(source.split(":")[1]), deterministic=True)
        return build_encoder(data_cfg, None)
    ckpt = Path(source)
    run_cfg = load_cfg(ckpt.parent / "config.yaml")
    if OmegaConf.to_container(run_cfg.dataset) != OmegaConf.to_container(data_cfg.dataset):
        raise ValueError(f"{ckpt.parent} has other dataset settings than {data_cfg_path}")
    return build_encoder(run_cfg, ckpt)


@torch.no_grad()
def embed(encoders: dict[str, torch.nn.Module | None], ds, batch_size: int, num_workers: int) -> dict:
    """-> {name: (N, 2C) float32}, and y: (N, 2), ids: (N,) str, for one split."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
                        worker_init_fn=partial(seed_worker, rank_offset=0))
    parts: dict[str, list[torch.Tensor]] = {n: [] for n in encoders}
    y = []
    for batch in loader:
        context = batch["context"].cuda(non_blocking=True)
        for name, encoder in encoders.items():
            out = input_stats(context.float()) if encoder is None else mean_std(encoder(context).float())
            parts[name].append(out.cpu())
        y.append(batch["physical_params"].float())
    return {"X": {n: torch.cat(v).numpy() for n, v in parts.items()}, "y": torch.cat(y).numpy(),
            "ids": np.array([f"{file}:{obj}:{t0}" for file, obj, t0 in ds.index])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-config", type=Path, required=True)
    ap.add_argument("--encoder", action="append", required=True, help="NAME=checkpoint | NAME=random:SEED | NAME=input")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=("train", "val", "test"))
    args = ap.parse_args()

    data_cfg = load_cfg(args.data_config)
    sources = dict(e.split("=", 1) for e in args.encoder)
    encoders = {name: build(src, data_cfg, args.data_config) for name, src in sources.items()}
    seed_everything(0, deterministic=True)
    per_split = {s: embed(encoders, dataset_for(data_cfg, s), args.batch_size, args.num_workers) for s in args.splits}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in encoders:
        arrays = {"num_frames": np.int64(data_cfg.dataset.num_frames)}
        for s, out in per_split.items():
            arrays.update({f"X_{s}": out["X"][name], f"y_{s}": out["y"], f"ids_{s}": out["ids"]})
        np.savez(args.out_dir / f"{name}_mean_std.npz", **arrays)
        (args.out_dir / f"{name}.json").write_text(json.dumps({
            "source": sources[name], "data_config": str(args.data_config), "readout": "mean_std",
            "splits": list(args.splits), "d": int(arrays["X_train"].shape[1]), "precision": "fp32", **git_info()}, indent=2))
    print(f"wrote {len(encoders)} files to {args.out_dir}: {', '.join(encoders)}")


if __name__ == "__main__":
    main()
