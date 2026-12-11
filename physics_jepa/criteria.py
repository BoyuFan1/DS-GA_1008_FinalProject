"""Anti-collapse criteria R(Z) added on top of the baseline (VICReg and SIGReg stay in model.py).

Each criterion takes an embedding matrix Z: (N, d), one row per sample, and returns a scalar.
The *_3d wrappers apply a criterion to JEPA feature maps exactly as model.vicreg_loss_3d applies VICReg.
"""
from collections import defaultdict

import torch
import torch.nn.functional as F
from einops import rearrange


def svreg_loss(z: torch.Tensor, num_slices: int, eps: float = 1e-4) -> torch.Tensor:
    """Sliced variance regularization (Ren et al., 2026, Eq. 1): E_u[max(0, 1 - std(Z u))^2], u ~ Unif(S^{d-1}).

    z: (N, d). Returns a scalar.
    The num_slices directions U: (d, num_slices) are drawn fresh at every call from torch's global RNG on z's
    device, so a run is reproducible from its seed. Computed in fp32 with autocast off.
    """
    with torch.autocast(device_type=z.device.type, enabled=False):
        z = z.float()
        u = torch.randn(z.shape[1], num_slices, device=z.device, dtype=torch.float32)
        u = u / u.norm(dim=0, keepdim=True)
        proj = z @ u                                                       # (N, num_slices)
        std = torch.sqrt(proj.var(dim=0, unbiased=True) + eps)             # (num_slices,)
        return F.relu(1.0 - std).pow(2).mean()


def svreg_loss_3d(
    x: torch.Tensor, y: torch.Tensor, sim_coeff: float, svreg_coeff: float, num_slices: int, n_chunks: int = 5
) -> dict[str, torch.Tensor]:
    """JEPA loss with SVReg, at the same granularity as model.vicreg_loss_3d.

    x (predictions), y (targets): (B, C, T, H, W) -> token rows (B*T*H*W, C), shuffled, split into n_chunks.
    Per chunk: sim_coeff * mse(x, y) + svreg_coeff * (R(x) + R(y)) / 2, the same x/y averaging as VICReg's
    std term. No stop-gradient on either side. Returns the mean over chunks of each logged term.
    """
    x = rearrange(x, "b c t h w -> (b t h w) c")
    y = rearrange(y, "b c t h w -> (b t h w) c")
    shuffle_idx = torch.randperm(x.shape[0], device=x.device)
    x_chunks = x[shuffle_idx].chunk(max(1, int(n_chunks)), dim=0)
    y_chunks = y[shuffle_idx].chunk(max(1, int(n_chunks)), dim=0)

    losses = defaultdict(list)
    for x_chunk, y_chunk in zip(x_chunks, y_chunks):
        repr_loss = F.mse_loss(x_chunk, y_chunk)
        svreg_x = svreg_loss(x_chunk, num_slices)
        svreg_y = svreg_loss(y_chunk, num_slices)
        svreg = (svreg_x + svreg_y) / 2
        losses["loss"].append(sim_coeff * repr_loss + svreg_coeff * svreg)
        losses["repr_loss"].append(repr_loss)
        losses["svreg_loss"].append(svreg)
        losses["svreg_loss_x"].append(svreg_x)
        losses["svreg_loss_y"].append(svreg_y)
    return {k: torch.stack(v).mean() for k, v in losses.items()}
