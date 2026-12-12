"""Gradient-norm calibration of the pooled_vc coefficient (docs/criterion_v0_spec.md, STOP 2). No training.

Usage: python scripts/calibrate_pooled.py configs/pooledvc-s1.yaml [configs/pooledvc-s2.yaml ...]
           [--steps 200] [--window 140 200] [--out results/calibration]

For each config: the encoder and predictor at their seeded initialization, train mode, the config's
autocast; for micro-batches 1..steps of the train split (the training order of epoch 0), the gradient
norm on the encoder parameters of each loss term separately (torch.autograd.grad, no optimizer step, so
the weights never change). Terms, each with the coefficient it has in the loss:
  pred       sim_coeff * prediction MSE
  token_std  std_coeff * token std term, token_cov  cov_coeff * token cov term (only if the coeff is > 0)
  pooled_var, pooled_cov   the var and cov parts of R_scaled (rescale applied, pooled_reg.coeff not applied)
The pooled_vc queue is filled as in training (2B rows per micro-batch, full after 128). Writes
<out>/<run_name>.csv (one row per micro-batch) and <out>/summary.json (means over the window, both ends
included, 1-based).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from physics_jepa.run_utils import EpochSeededSampler, compute_info, peak_memory_gb
from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose

POOLED_LOGS = ("pooled_var_term", "pooled_cov_term", "pooled_std_mean", "queue_fill")


def grad_norm(term: torch.Tensor, params: list[torch.nn.Parameter]) -> float:
    """L2 norm of d term / d params, over all params together; the graph is kept for the next term."""
    grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum(g.pow(2).sum() for g in grads if g is not None)).item()


def loss_terms(trainer: JepaTrainer, batch: dict, encoder: torch.nn.Module, predictor: torch.nn.Module,
               loss_fn) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """One micro-batch, forward as JepaTrainer.pred_fn -> ({term: scalar with graph}, pooled logs)."""
    cfg = trainer.train_cfg
    ctx, tgt = batch["context"].cuda(non_blocking=True), batch["target"].cuda(non_blocking=True)
    with torch.autocast("cuda", dtype=trainer.amp_dtype or torch.bfloat16, enabled=trainer.amp_dtype is not None):
        ctx_embed, tgt_embed = encoder(ctx), encoder(tgt)                 # (B, C, H, W)
        pred = predictor(ctx_embed)
    pred, tgt_embed = pred.float(), tgt_embed.float()
    token = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2))           # as pred_fn for 4-D feature maps
    terms = {"pred": cfg.sim_coeff * token["repr_loss"]}
    if cfg.std_coeff > 0:
        terms["token_std"] = cfg.std_coeff * token["std_loss"]
    if cfg.cov_coeff > 0:
        terms["token_cov"] = cfg.cov_coeff * token["cov_loss"]
    parts, logs = trainer.pooled_reg.scaled_terms(ctx_embed, tgt_embed, training=True)
    terms["pooled_var"] = parts["var"]
    if trainer.pooled_reg.cfg["use_cov"]:
        terms["pooled_cov"] = parts["cov"]
    return terms, {k: logs[k].item() for k in POOLED_LOGS}


def calibrate(config: Path, steps: int) -> tuple[str, list[dict], dict]:
    """config -> (run_name, one record per micro-batch: grad norms, term values, pooled logs, compute info)."""
    cfg = compose(str(config))
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = True
    trainer = JepaTrainer(cfg)
    (encoder, predictor), loss_fn = trainer.get_model_components()
    encoder.train()
    predictor.train()
    params = list(encoder.parameters())
    if isinstance(trainer.train_loader.sampler, EpochSeededSampler):
        trainer.train_loader.sampler.set_epoch(0, 0)

    records = []
    for step, batch in enumerate(trainer.train_loader, start=1):
        terms, logs = loss_terms(trainer, batch, encoder, predictor, loss_fn)
        record = {"micro_batch": step, **logs}
        for name, term in terms.items():
            record[f"{name}_value"] = term.item()
            record[f"{name}_grad"] = grad_norm(term, params)
        records.append(record)
        if step % 20 == 0:
            print(f"{cfg.train.run_name} micro-batch {step}: " +
                  " ".join(f"{k}={v:.3g}" for k, v in record.items() if k.endswith("_grad")), flush=True)
        if step == steps:
            break
    info = compute_info(trainer.amp, cfg.seed, trainer.deterministic, trainer.cudnn_benchmark)
    return cfg.train.run_name, records, info


def window_means(records: list[dict], lo: int, hi: int) -> dict[str, float]:
    """Mean of every numeric column over micro-batches lo..hi (1-based, inclusive)."""
    rows = [r for r in records if lo <= r["micro_batch"] <= hi]
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if k != "micro_batch"} | {"n": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", type=Path)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--window", type=int, nargs=2, default=(140, 200))
    ap.add_argument("--out", type=Path, default=Path("results/calibration"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"steps": args.steps, "window": list(args.window), "weights": "seeded initialization, no update",
               "runs": {}}
    for config in args.configs:
        start = time.time()
        name, records, info = calibrate(config, args.steps)
        with open(args.out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        summary["runs"][name] = {"config": str(config), "window_mean": window_means(records, *args.window),
                                 "minutes": (time.time() - start) / 60, "compute": info,
                                 "peak_mem_alloc_gb": peak_memory_gb()}
        torch.cuda.empty_cache()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["runs"], indent=2))


if __name__ == "__main__":
    main()
