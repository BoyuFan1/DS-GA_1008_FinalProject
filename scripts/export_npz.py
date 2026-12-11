"""Export frozen-encoder embeddings of every active_matter window in score.py's .npz format.

Usage:
  python scripts/export_npz.py --config <run>/config.yaml --ckpt <run>/last.pt --out embeddings/vicreg.npz
  python scripts/export_npz.py --config configs/vicreg.yaml --random-init --seed 0 --out embeddings/random_init.npz
Options: --pool avg|avg2x2 (default avg), --tokens val [train ...], --batch-size, --num-workers.

The encoder runs in eval mode, in fp32 with deterministic cuDNN, under no_grad, on the context
clip of each window, with no input noise (the config's input normalization is kept): the same
checkpoint always gives the same embeddings. Writes:
  <out>.npz         X_<s>: (N_s, d), y_<s>: (N_s, 2) raw (alpha, zeta), ids_<s>: "file:object:t0",
                    num_frames, for s in train, val, test, in the loader's window order.
  <out>_tokens.npz  with --tokens: Z_tokens_<s>: (N_s * H * W, C), every spatial position of the
                    encoder's feature map as one row (input of scripts/diagnostics.py).
  <out>.json        provenance: checkpoint, config, pooling, git commit, shapes.
Test embeddings are written because score.py's format needs them; scoring on test is
`python score.py --test`, run by a human only.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from physics_jepa.data import WellDatasetForJEPA, get_dataset, seed_worker
from physics_jepa.model import get_model_and_loss_cnn
from physics_jepa.run_utils import git_info, seed_everything
from physics_jepa.utils.hydra import compose

SPLITS = ("train", "val", "test")
POOLS = ("avg", "avg2x2")


def load_cfg(path: Path) -> DictConfig:
    """A run's saved config.yaml as is, or a configs/*.yaml experiment composed through Hydra."""
    cfg = OmegaConf.load(path)
    return compose(str(path)) if "defaults" in cfg else cfg


def build_encoder(cfg: DictConfig, ckpt: Path | None) -> torch.nn.Module:
    """The config's encoder with weights from last.pt or a ConvEncoder_*.pth state dict; random if ckpt is None."""
    encoder, _, _ = get_model_and_loss_cnn(cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
                                           in_chans=cfg.dataset.num_chans)
    if ckpt is not None:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = state["components"][0] if "components" in state else state
        encoder.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    return encoder.cuda().eval()


def pool(feats: torch.Tensor, how: str) -> torch.Tensor:
    """feats: (B, C, *spatial) -> avg: (B, C); avg2x2: (B, 4C), the mean over each quadrant of the last two axes."""
    if how == "avg":
        return feats.flatten(2).mean(dim=2)
    if feats.dim() == 5:  # (B, C, T, H, W): average time first
        feats = feats.mean(dim=2)
    return F.adaptive_avg_pool2d(feats, 2).flatten(1)


def tokens_of(feats: torch.Tensor) -> torch.Tensor:
    """feats: (B, C, *spatial) -> (B * prod(spatial), C), one row per position."""
    return feats.flatten(2).transpose(1, 2).reshape(-1, feats.shape[1])


def dataset_for(cfg: DictConfig, split: str) -> WellDatasetForJEPA:
    """Every window of `split`, stride as in training, no noise, the config's normalization."""
    return get_dataset(cfg.dataset.name, cfg.dataset.num_frames, split=split, resolution=cfg.dataset.resolution,
                       offset=cfg.dataset.offset, noise_std=0.0, normalize=cfg.dataset.get("normalize", False))


@torch.no_grad()
def embed_split(encoder: torch.nn.Module, ds: WellDatasetForJEPA, how: str, keep_tokens: bool,
                batch_size: int, num_workers: int) -> dict[str, np.ndarray]:
    """-> X: (N, d) float32, y: (N, 2) float32 (alpha, zeta), ids: (N,) str, and tokens: (N*H*W, C) if asked."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
                        worker_init_fn=partial(seed_worker, rank_offset=0))
    X, y, tokens = [], [], []
    for batch in loader:
        feats = encoder(batch["context"].cuda(non_blocking=True)).float()  # (B, C, *spatial)
        X.append(pool(feats, how).cpu())
        y.append(batch["physical_params"].float())
        if keep_tokens:
            tokens.append(tokens_of(feats).cpu())
    out = {"X": torch.cat(X).numpy(), "y": torch.cat(y).numpy(),
           "ids": np.array([f"{file}:{obj}:{t0}" for file, obj, t0 in ds.index])}
    if keep_tokens:
        out["tokens"] = torch.cat(tokens).numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, help="last.pt or ConvEncoder_*.pth")
    ap.add_argument("--random-init", action="store_true", help="no checkpoint: the 'nothing learned' floor")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random initialization")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", choices=POOLS, default="avg")
    ap.add_argument("--tokens", nargs="*", choices=SPLITS[:2], default=[], help="splits whose tokens to export")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()
    if (args.ckpt is None) == (not args.random_init):
        ap.error("give exactly one of --ckpt and --random-init")

    seed_everything(args.seed, deterministic=True)
    cfg = load_cfg(args.config)
    encoder = build_encoder(cfg, args.ckpt)

    arrays, token_arrays, shapes = {"num_frames": np.int64(cfg.dataset.num_frames)}, {}, {}
    for split in SPLITS:
        ds = dataset_for(cfg, split)
        out = embed_split(encoder, ds, args.pool, split in args.tokens, args.batch_size, args.num_workers)
        arrays.update({f"X_{split}": out["X"], f"y_{split}": out["y"], f"ids_{split}": out["ids"]})
        shapes[split] = list(out["X"].shape)
        if "tokens" in out:
            token_arrays[f"Z_tokens_{split}"] = out["tokens"]
            shapes[f"tokens_{split}"] = list(out["tokens"].shape)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    if token_arrays:
        np.savez(args.out.with_name(f"{args.out.stem}_tokens.npz"), **token_arrays)
    args.out.with_suffix(".json").write_text(json.dumps({
        "config": str(args.config), "ckpt": str(args.ckpt) if args.ckpt else None,
        "random_init_seed": args.seed if args.random_init else None, "pool": args.pool,
        "normalize": bool(cfg.dataset.get("normalize", False)), "precision": "fp32", "shapes": shapes, **git_info(),
    }, indent=2))
    print(f"wrote {args.out} {shapes}")


if __name__ == "__main__":
    main()
