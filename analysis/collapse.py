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


def group_means(Z: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z: (N, d), ids: (N,) group labels -> means (G, d), counts (G,), and inverse (N,): row n is in group inverse[n]."""
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), Z.shape[1]))
    np.add.at(sums, inverse, Z)
    return sums / counts[:, None], counts, inverse


def variance_tree(X: ArrayLike, traj_ids: np.ndarray, combo_ids: np.ndarray,
                  standardize_with: ArrayLike | None = None) -> dict[str, Any]:
    """X: (N, d) pooled embeddings, traj_ids, combo_ids: (N,) labels of each row's trajectory and parameter
    combination (every trajectory inside one combination) -> nested decomposition of the sum of squares of X.

    Around the grand mean mu, with mu_c the mean of combination c and mu_t of trajectory t (exact identity):
        SS_total = SS_combo + SS_traj + SS_window
        SS_combo  = sum_c N_c ||mu_c - mu||^2          between parameter combinations (label-relevant)
        SS_traj   = sum_t N_t ||mu_t - mu_c(t)||^2     between trajectories of the same combination
        SS_window = sum_n ||x_n - mu_t(n)||^2          between windows of one trajectory (time evolution)
    standardize_with: (M, d) reference rows (the train embeddings); X is first z-scored per dimension with
    their mean and population std, as StandardScaler does before the probes (a zero std is replaced by 1).
    When X is the reference itself every dimension has SS = N, so a share is the mean of the per-dimension shares.

    Returns n, d, standardized, ss_total, ss_combo, ss_traj, ss_window (floats), share_combo, share_traj,
    share_window (each SS / SS_total), and per_dim: {ss_total, ss_combo, ss_traj, ss_window: (d,)}.
    """
    X = as_matrix(X)
    traj_ids, combo_ids = np.asarray(traj_ids), np.asarray(combo_ids)
    if traj_ids.shape != (len(X),) or combo_ids.shape != (len(X),):
        raise ValueError(f"expected ids of shape ({len(X)},), got {traj_ids.shape} and {combo_ids.shape}")
    if standardize_with is not None:
        ref = as_matrix(standardize_with)
        if ref.shape[1] != X.shape[1]:
            raise ValueError(f"reference has {ref.shape[1]} dimensions, X has {X.shape[1]}")
        std = per_dim_std(ref)
        X = (X - ref.mean(axis=0)) / np.where(std > 0, std, 1.0)

    mu = X.mean(axis=0)
    traj_mu, traj_n, traj_of_row = group_means(X, traj_ids)
    combo_mu, combo_n, combo_of_row = group_means(X, combo_ids)
    combo_of_traj = np.zeros(len(traj_n), dtype=np.int64)
    combo_of_traj[traj_of_row] = combo_of_row
    if not (combo_of_traj[traj_of_row] == combo_of_row).all():
        raise ValueError("a trajectory spans more than one combination")

    per_dim = {
        "ss_total": ((X - mu) ** 2).sum(axis=0),
        "ss_combo": (combo_n[:, None] * (combo_mu - mu) ** 2).sum(axis=0),
        "ss_traj": (traj_n[:, None] * (traj_mu - combo_mu[combo_of_traj]) ** 2).sum(axis=0),
        "ss_window": ((X - traj_mu[traj_of_row]) ** 2).sum(axis=0),
    }
    totals = {k: float(v.sum()) for k, v in per_dim.items()}
    out: dict[str, Any] = {"n": len(X), "d": X.shape[1], "standardized": standardize_with is not None, **totals}
    for part in ("combo", "traj", "window"):
        out[f"share_{part}"] = totals[f"ss_{part}"] / totals["ss_total"] if totals["ss_total"] > 0 else float("nan")
    out["per_dim"] = per_dim
    return out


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
