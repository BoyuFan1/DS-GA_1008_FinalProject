import argparse
from pathlib import Path
from omegaconf import OmegaConf
import torch

from .criteria import PooledVC
from .train import Trainer
from .utils.hydra import compose

class JepaTrainer(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.pooled_reg = PooledVC.from_cfg(self.train_cfg.get("pooled_reg"))

    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components
        # train.amp: encoder/predictor forward under autocast; the loss and its statistics always in fp32
        with torch.autocast("cuda", dtype=self.amp_dtype or torch.bfloat16, enabled=self.amp_dtype is not None):
            ctx_embed = encoder(batch['context'])
            tgt_embed = encoder(batch['target'])
            pred = predictor(ctx_embed)
        pred, tgt_embed = pred.float(), tgt_embed.float()
        
        # Compute loss on projected embeddings
        if len(pred.shape) < 5:
            loss_dict = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2))
        else:
            loss_dict = loss_fn(pred, tgt_embed)

        # train.pooled_reg: between-sample term on the pooled encoder outputs; reads/writes its queue only in training
        if self.pooled_reg is not None:
            added, logs = self.pooled_reg(ctx_embed, tgt_embed, training=encoder.training and torch.is_grad_enabled())
            loss_dict = {**loss_dict, "loss": loss_dict["loss"] + added, **logs}

        return pred, loss_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, default=f"{Path(__file__).parent.parent}/configs/train_grayscott.yml")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--encoder_path", type=str, default=None)
    parser.add_argument("--predictor_path", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    # cfg.train.encoder_path = args.encoder_path
    # cfg.train.predictor_path = args.predictor_path
    
    cfg.model.objective = "jepa"

    print(OmegaConf.to_yaml(cfg, resolve=True))

    trainer = JepaTrainer(cfg)
    trainer.train()