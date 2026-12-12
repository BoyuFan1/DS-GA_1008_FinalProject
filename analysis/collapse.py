"""Collapse metrics on an embedding matrix Z: (N, d), N samples, d dimensions.

Every number about collapse in this project comes from these functions. They
accept a numpy array or a torch tensor and compute in float64 numpy.

Conventions (changing one is a team decision):
- Standard deviations are population std (ddof=0).
- The singular spectrum is that of the column-centered Z, so a constant offset
  shared by all samples carries no rank.
- Rounding floor: centering leaves residue of order eps * max|Z| in every entry,
  so a constant column gets a std of ~1e-17 instead of 0. Stds below
  floor = eps * max(N, d) * max|Z| and singular values below floor * sqrt(N)
  are set to exactly 0 (numpy's matrix_rank uses the same kind of tolerance).
- RankMe (Garrido et al. 2022; the effective rank of Roy & Vetterli 2007) is
  exp(H(p)) with p_k = s_k / sum(s) over that centered spectrum, using
  0 log 0 = 0 instead of the paper's +1e-7. A spectrum that is all zero (every
  sample identical) is fully collapsed and gets RankMe = 1.
"""

from typing import Any

import numpy as np
import torch

ArrayLike = np.ndarray | torch.Tensor


def as_matrix(Z: ArrayLike) -> np.ndarray:
    """Z: (N, d) numpy or torch -> (N, d) float64 numpy."""
    if isinstance(Z, torch.Tensor):
        Z = Z.detach().cpu().numpy()
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError(f"expected Z of shape (N, d), got {Z.shape}")
    if not np.isfinite(Z).all():
        raise ValueError("Z contains NaN or inf")
    return Z


def rounding_floor(Z: np.ndarray) -> float:
    """Z: (N, d) float64 -> rounding level of a centered entry of Z (module docstring)."""
    n, d = Z.shape
    return float(np.finfo(np.float64).eps * max(n, d) * np.abs(Z).max(initial=0.0))


def per_dim_std(Z: ArrayLike) -> np.ndarray:
    """Z: (N, d) -> (d,) population std of each column, rounding residue set to 0."""
    Z = as_matrix(Z)
    std = Z.std(axis=0)
    std[std <= rounding_floor(Z)] = 0.0
    return std


def singular_spectrum(Z: ArrayLike) -> np.ndarray:
    """Z: (N, d) -> (min(N, d),) singular values of the column-centered Z, descending.

    Values at rounding level (see the module docstring) are returned as 0.
    """
    Z = as_matrix(Z)
    s = np.linalg.svd(Z - Z.mean(axis=0), compute_uv=False)
    s[s <= rounding_floor(Z) * np.sqrt(Z.shape[0])] = 0.0
    return s


def rankme_from_spectrum(s: np.ndarray) -> float:
    """s: (k,) non-negative singular values -> RankMe in [1, k]."""
    total = s.sum()
    if total == 0.0:
        return 1.0
    p = s / total
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def rankme(Z: ArrayLike) -> float:
    """Z: (N, d) -> RankMe of its centered spectrum, in [1, min(N, d)]."""
    return rankme_from_spectrum(singular_spectrum(Z))


def variance_share(s: np.ndarray, top: int) -> float:
    """s: (k,) singular values, descending -> share of variance in the top `top` directions.

    Variance in direction k is proportional to s_k**2. An all-zero spectrum
    returns 1.0 (fully collapsed: nothing outside the top directions).
    """
    var = s**2
    total = var.sum()
    if total == 0.0:
        return 1.0
    return float(var[:top].sum() / total)


def pca_2d(Z: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Z: (N, d) -> coordinates (N, 2) on the top two principal axes of the column-centered Z, and the
    share of variance each axis explains (2,).

    Each axis is signed so that its largest-magnitude loading is positive (deterministic across runs).
    """
    Z = as_matrix(Z)
    Zc = Z - Z.mean(axis=0)
    _, s, vt = np.linalg.svd(Zc, full_matrices=False)
    axes = vt[:2]                                                       # (2, d)
    axes = axes * np.sign(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)])[:, None]
    var = s**2
    share = var[:2] / var.sum() if var.sum() > 0 else np.zeros(len(axes))
    return Zc @ axes.T, share


def between_share(pooled: ArrayLike, tokens: ArrayLike) -> float:
    """pooled: (N, d) per-sample means of the tokens, tokens: (N * P, d) -> between-sample share of the variance.

    Law of total variance, per dimension c: var(tokens)_c = var(pooled)_c (between samples) + mean over samples
    of the within-sample variance. Returns sum_c var(pooled)_c / sum_c var(tokens)_c, in [0, 1]: 1 when every
    position of a sample has the same vector, 0 when all samples share the same mean. Population variances.
    tokens may be a random subsample of the rows (its variance is then an estimate).
    """
    pooled_var = as_matrix(pooled).var(axis=0).sum()
    tokens_var = as_matrix(tokens).var(axis=0).sum()
    return float(pooled_var / tokens_var) if tokens_var > 0 else float("nan")

def variance_split(pooled_std: ArrayLike, token_std: ArrayLike) -> tuple[float, float]:
    """pooled_std, token_std: (d,) per_dim_std of the pooled embeddings and of their tokens -> (within, between).

    The law of total variance of between_share, summed over the d dimensions: between = sum_c var(pooled)_c,
    within = sum_c var(tokens)_c - between, so between / (within + between) is between_share.
    """
    pooled_std, token_std = (np.asarray(s, dtype=np.float64) for s in (pooled_std, token_std))
    if pooled_std.ndim != 1 or pooled_std.shape != token_std.shape:
        raise ValueError(f"expected two (d,) stds, got {pooled_std.shape} and {token_std.shape}")
    between, total = float(np.square(pooled_std).sum()), float(np.square(token_std).sum())
    return total - between, between


def collapse_report(Z: ArrayLike, dead_rel_std: float = 1e-3) -> dict[str, Any]:
    """Z: (N, d) -> every collapse metric of Z in one dict.

    A dimension is near-dead when its std is at most `dead_rel_std` times the
    largest per-dimension std (scale-free, so runs with different embedding
    scales are comparable). If every std is zero, all d dimensions are dead.
    The relative count misses a uniform shrink of every dimension, so the
    absolute stds (max, median, mean, min) are reported next to it.

    Returns scalars (n, d, rankme, rankme_frac, n_dead_dims, dead_rel_std,
    std_max, std_median, std_mean, std_min, var_top1, var_top10) and the arrays
    per_dim_std: (d,) and spectrum: (min(N, d),).
    """
    Z = as_matrix(Z)
    n, d = Z.shape
    std = per_dim_std(Z)
    s = singular_spectrum(Z)
    rm = rankme_from_spectrum(s)
    return {
        "n": n,
        "d": d,
        "rankme": rm,
        "rankme_frac": rm / min(n, d),
        "n_dead_dims": int((std <= dead_rel_std * std.max()).sum()),
        "dead_rel_std": dead_rel_std,
        "std_max": float(std.max()),
        "std_median": float(np.median(std)),
        "std_mean": float(std.mean()),
        "std_min": float(std.min()),
        "var_top1": variance_share(s, 1),
        "var_top10": variance_share(s, 10),
        "per_dim_std": std,
        "spectrum": s,
    }
