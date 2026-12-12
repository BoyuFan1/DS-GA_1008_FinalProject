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


# ---- pooled_vc: between-sample variance/covariance on pooled vectors, with a FIFO queue (docs/criterion_v0_spec.md)

POOLED_REG_DEFAULTS = {"enabled": False, "coeff": 1.0, "var_coeff": 1.0, "cov_coeff": 1.0, "gamma": 1.0,
                       "queue_size": 2048, "rescale": True, "use_cov": True, "cov_mode": "cov"}
COV_MODES = ("cov", "corr")


def pool_tokens(feats: torch.Tensor) -> torch.Tensor:
    """feats: (B, C, *spatial) -> (B, C), the mean over every non-batch, non-channel axis.

    The same reduction as scripts/export_npz.py's pool(feats, "avg"), i.e. the vector score.py probes.
    """
    return feats.flatten(2).mean(dim=2)


def pooled_vc_terms(a: torch.Tensor, gamma: float, eps: float = 1e-4, cov_mode: str = "cov") -> dict[str, torch.Tensor]:
    """a: (N, d) pooled vectors -> scalar terms, in fp32 with autocast off, a centered with its own mean.

    var_term = mean_c relu(gamma - sqrt(var_c + eps)), cov_term = sum of squared off-diagonal cov entries / d.
    Conventions as model.vicreg_loss: biased variance, covariance divided by max(1, N - 1).
    cov_mode "cov": covariance of the centered columns, so cov_term scales with std^4 and its gradient with
    std^3 (small while the pooled std is small). "corr": the centered columns are first divided by their
    detached std (clamp_min 1e-3), as zscore_for_cov in model.vicreg_loss, so cov_term penalizes correlations
    whatever the scale; the gradient flows through the numerator only.
    std_mean: mean per-dimension std (diagnostic).
    Finite-sample floor: even for an isotropic N(0, I) embedding every off-diagonal sample covariance has
    variance ~1/(N - 1), so E[cov_term] ~ (d - 1) / (N - 1): 0.062 with a full queue (N = 2064, d = 128),
    8.5 for one micro-batch alone (N = 16, the queue_size = 0 ablation). Not corrected on purpose.
    """
    with torch.autocast(device_type=a.device.type, enabled=False):
        a = a.float()
        n, d = a.shape
        a = a - a.mean(dim=0)
        std = torch.sqrt(a.var(dim=0, unbiased=False) + eps)              # (d,)
        if cov_mode == "corr":
            a = a / std.detach().clamp_min(1e-3)
        cov = (a.T @ a) / max(1, n - 1)                                     # (d, d)
        off_diag = cov - torch.diag(torch.diagonal(cov))
        return {"var_term": F.relu(gamma - std).mean(), "cov_term": off_diag.pow(2).sum() / d,
                "std_mean": std.mean()}


class PooledQueue:
    """FIFO of detached pooled vectors: rows (K_filled, d), oldest first, K_filled <= size."""

    def __init__(self, size: int):
        self.size = int(size)
        self.rows: torch.Tensor | None = None

    def get(self, like: torch.Tensor) -> torch.Tensor:
        """Stored rows (K_filled, d) on like's device; (0, d) when empty or size is 0."""
        if self.rows is None:
            return like.new_zeros((0, like.shape[1]), dtype=torch.float32)
        self.rows = self.rows.to(like.device)
        return self.rows

    def push(self, rows: torch.Tensor) -> None:
        """rows: (n, d) -> appended after detaching, keeping only the newest `size` rows."""
        if self.size <= 0:
            return
        rows = rows.detach().float()
        stored = rows if self.rows is None else torch.cat([self.rows.to(rows.device), rows])
        self.rows = stored[-self.size:]

    def state_dict(self) -> dict:
        return {"size": self.size, "rows": None if self.rows is None else self.rows.cpu()}

    def load_state_dict(self, state: dict | None) -> None:
        if state is None:
            return
        if state["size"] != self.size:
            raise ValueError(f"queue size {state['size']} in the checkpoint, {self.size} in the config")
        self.rows = state["rows"]


class PooledVC:
    """R(Z) on the pooled encoder outputs of context and target, across samples (docs/criterion_v0_spec.md).

    Training: A = cat([p, queue]) with p = cat([pool(ctx), pool(tgt)]): (2B, d) carrying gradient and the queue
    (K_filled, d) detached; R = var_coeff * var_term + cov_coeff * cov_term (cov only if use_cov; cov_mode
    "cov" or "corr", see pooled_vc_terms), times
    N / (2B) when rescale (only the 2B current rows carry gradient); then p is enqueued. Validation and
    no_grad: the queue is neither read nor written, A = p.
    """

    def __init__(self, cfg: dict):
        unknown = set(cfg) - set(POOLED_REG_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown pooled_reg keys: {sorted(unknown)}")
        self.cfg = {**POOLED_REG_DEFAULTS, **cfg}
        if self.cfg["cov_mode"] not in COV_MODES:
            raise ValueError(f"pooled_reg.cov_mode must be one of {COV_MODES}, got {self.cfg['cov_mode']!r}")
        self.queue = PooledQueue(self.cfg["queue_size"])

    @classmethod
    def from_cfg(cls, cfg) -> "PooledVC | None":
        """train.pooled_reg (a mapping or None) -> a PooledVC, or None when absent or not enabled."""
        cfg = dict(cfg or {})
        return cls(cfg) if cfg.get("enabled", False) else None

    def scaled_terms(self, ctx_embed: torch.Tensor, tgt_embed: torch.Tensor,
                     training: bool) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """ctx_embed, tgt_embed: (B, C, *spatial) encoder outputs -> ({"var", "cov"}: scalar parts of R_scaled,
        logged terms). var = var_coeff * var_term * s, cov = cov_coeff * cov_term * s (0 unless use_cov),
        s = N / (2B) if rescale else 1. Enqueues p after computing them when training.
        """
        p = torch.cat([pool_tokens(ctx_embed.float()), pool_tokens(tgt_embed.float())])   # (2B, C)
        a = torch.cat([p, self.queue.get(p)]) if training else p                            # (N, C)
        terms = pooled_vc_terms(a, self.cfg["gamma"], cov_mode=self.cfg["cov_mode"])
        s = a.shape[0] / p.shape[0] if self.cfg["rescale"] else 1.0
        parts = {"var": self.cfg["var_coeff"] * terms["var_term"] * s,
                 "cov": self.cfg["cov_coeff"] * terms["cov_term"] * s if self.cfg["use_cov"] else p.new_zeros(())}
        if training:
            self.queue.push(p)
        fill = self.queue.rows.shape[0] if self.queue.rows is not None else 0
        logs = {"pooled_var_term": terms["var_term"].detach(), "pooled_cov_term": terms["cov_term"].detach(),
                "pooled_std_mean": terms["std_mean"].detach(),
                "queue_fill": torch.tensor(float(fill), device=p.device)}
        return parts, logs

    def __call__(self, ctx_embed: torch.Tensor, tgt_embed: torch.Tensor,
                 training: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """ctx_embed, tgt_embed: (B, C, *spatial) encoder outputs -> (coeff * R_scaled, logged terms)."""
        parts, logs = self.scaled_terms(ctx_embed, tgt_embed, training)
        added = self.cfg["coeff"] * (parts["var"] + parts["cov"])
        return added, {**logs, "pooled_reg": added.detach()}

    def state_dict(self) -> dict:
        return {"queue": self.queue.state_dict()}

    def load_state_dict(self, state: dict | None) -> None:
        self.queue.load_state_dict(None if state is None else state["queue"])
