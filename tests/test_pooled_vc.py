"""Tests for the pooled_vc criterion (physics_jepa/criteria.py, docs/criterion_v0_spec.md) and its trainer hook."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from export_npz import pool as export_pool  # noqa: E402
from physics_jepa.criteria import PooledQueue, PooledVC, pool_tokens, pooled_vc_terms  # noqa: E402
from physics_jepa.train_jepa import JepaTrainer  # noqa: E402


def make_reg(**cfg) -> PooledVC:
    return PooledVC({"enabled": True, **cfg})


@pytest.mark.parametrize("shape", [(8, 128, 14, 14), (8, 128, 2, 14, 14)])
def test_pooled_shape_and_same_reduction_as_the_export(shape: tuple) -> None:
    feats = torch.randn(shape)

    p = pool_tokens(feats)

    assert p.shape == (8, 128)
    torch.testing.assert_close(p, export_pool(feats, "avg"))


def test_queue_is_fifo_and_capped() -> None:
    q = PooledQueue(size=5)
    for k in range(3):
        q.push(torch.full((2, 4), float(k)))  # rows 0,0,1,1,2,2 -> the oldest one is dropped

    rows = q.get(torch.zeros(1, 4))

    assert rows.shape == (5, 4)
    assert rows[:, 0].tolist() == [0.0, 1.0, 1.0, 2.0, 2.0]


def test_queue_of_size_zero_stays_empty() -> None:
    q = PooledQueue(size=0)
    q.push(torch.randn(16, 4))

    assert q.get(torch.zeros(1, 4)).shape == (0, 4)


def test_queue_rows_are_detached_and_gradient_reaches_only_current_rows() -> None:
    reg = make_reg(queue_size=64)
    reg(torch.randn(8, 16, 3, 3), torch.randn(8, 16, 3, 3), training=True)  # fill the queue with 16 rows
    ctx = torch.randn(8, 16, 3, 3, requires_grad=True)
    tgt = torch.randn(8, 16, 3, 3, requires_grad=True)

    added, _ = reg(ctx, tgt, training=True)
    added.backward()

    assert ctx.grad.abs().sum() > 0 and tgt.grad.abs().sum() > 0
    rows = reg.queue.rows
    assert not rows.requires_grad and rows.grad_fn is None and rows.shape == (32, 16)


def test_no_queue_read_or_write_outside_training() -> None:
    reg = make_reg(queue_size=64)
    reg(torch.randn(4, 8, 2, 2), torch.randn(4, 8, 2, 2), training=True)
    before = reg.queue.rows.clone()

    added_eval, logs = reg(torch.randn(4, 8, 2, 2), torch.randn(4, 8, 2, 2), training=False)

    torch.testing.assert_close(reg.queue.rows, before)
    assert logs["queue_fill"].item() == 8
    assert torch.isfinite(added_eval)


def test_isotropic_batch_is_penalized_less_than_rank_one() -> None:
    g = torch.Generator().manual_seed(0)
    iso = torch.randn(512, 128, generator=g)
    rank1 = torch.randn(512, 1, generator=g) * torch.randn(1, 128, generator=g)

    terms = {name: pooled_vc_terms(a, gamma=1.0) for name, a in [("iso", iso), ("rank1", rank1)]}
    r = {name: t["var_term"] + t["cov_term"] for name, t in terms.items()}

    assert r["iso"] < r["rank1"]
    # Finite-sample floor: for N(0, I) each off-diagonal sample covariance has variance ~1/N, so
    # cov_term ~ (d - 1) / N (0.25 here; 0.06 with a full 2048-row queue; ~8.5 with 2B = 16 rows alone).
    assert terms["iso"]["cov_term"].item() == pytest.approx(127 / 512, rel=0.2)


def test_terms_match_their_definition() -> None:
    a = torch.randn(64, 8, dtype=torch.float64)
    c = a - a.mean(0)
    std = torch.sqrt(c.var(0, unbiased=False) + 1e-4)
    cov = c.T @ c / 63

    terms = pooled_vc_terms(a, gamma=1.0)

    torch.testing.assert_close(terms["var_term"], F.relu(1 - std).mean().float())
    torch.testing.assert_close(terms["cov_term"], ((cov ** 2).sum() - (cov.diag() ** 2).sum()).float() / 8)


def test_corr_mode_penalizes_correlations_whatever_the_scale() -> None:
    a = torch.randn(64, 8, dtype=torch.float64)
    a[:, 1] += a[:, 0]                                          # one correlated pair
    c = a - a.mean(0)
    std = torch.sqrt(c.var(0, unbiased=False) + 1e-4)
    z = c / std
    corr = z.T @ z / 63

    terms = pooled_vc_terms(a, gamma=1.0, cov_mode="corr")
    scaled = {mode: pooled_vc_terms(a * 10, gamma=1.0, cov_mode=mode)["cov_term"] for mode in ("cov", "corr")}

    torch.testing.assert_close(terms["cov_term"], ((corr ** 2).sum() - (corr.diag() ** 2).sum()).float() / 8)
    torch.testing.assert_close(terms["var_term"], pooled_vc_terms(a, gamma=1.0)["var_term"])
    torch.testing.assert_close(scaled["corr"], terms["cov_term"], rtol=1e-3, atol=0)   # up to eps in the std
    torch.testing.assert_close(scaled["cov"], pooled_vc_terms(a, gamma=1.0)["cov_term"] * 1e4, rtol=1e-3, atol=0)


def test_corr_mode_divides_by_a_detached_std() -> None:
    a = torch.randn(32, 6, dtype=torch.float64, requires_grad=True)
    c = a - a.mean(0)
    std = torch.sqrt(c.var(0, unbiased=False) + 1e-4).detach()
    z = c / std
    cov = z.T @ z / 31
    expected = torch.autograd.grad(((cov ** 2).sum() - (cov.diag() ** 2).sum()) / 6, a)[0]

    got = torch.autograd.grad(pooled_vc_terms(a, gamma=1.0, cov_mode="corr")["cov_term"], a)[0]

    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-6)   # computed in fp32


def test_cov_mode_default_and_validation() -> None:
    a = torch.randn(4, 8, 2, 2), torch.randn(4, 8, 2, 2)
    default, explicit = make_reg(), make_reg(cov_mode="cov")

    torch.testing.assert_close(default(*a, training=False)[0], explicit(*a, training=False)[0])
    assert default.cfg["cov_mode"] == "cov"
    with pytest.raises(ValueError):
        make_reg(cov_mode="correlation")


def test_rescale_and_use_cov() -> None:
    torch.manual_seed(0)
    feats = [torch.randn(4, 8, 2, 2) for _ in range(4)]
    regs = {"plain": make_reg(rescale=False), "scaled": make_reg(rescale=True), "var": make_reg(rescale=False, use_cov=False)}
    for reg in regs.values():
        reg(feats[0], feats[1], training=True)  # 8 rows in the queue

    out = {name: reg(feats[2], feats[3], training=True) for name, reg in regs.items()}

    torch.testing.assert_close(out["scaled"][0], out["plain"][0] * 16 / 8)  # N / (2B) = (8 + 8) / 8
    torch.testing.assert_close(out["var"][0], out["var"][1]["pooled_var_term"])


def test_config_and_checkpoint_state() -> None:
    assert PooledVC.from_cfg(None) is None
    assert PooledVC.from_cfg({"enabled": False}) is None
    with pytest.raises(ValueError):
        PooledVC.from_cfg({"enabled": True, "queue": 10})
    reg = make_reg(queue_size=32)
    reg(torch.randn(4, 8, 2, 2), torch.randn(4, 8, 2, 2), training=True)

    restored = make_reg(queue_size=32)
    restored.load_state_dict(reg.state_dict())

    torch.testing.assert_close(restored.queue.rows, reg.queue.rows)
    with pytest.raises(ValueError):
        make_reg(queue_size=16).load_state_dict(reg.state_dict())


def bare_trainer(queue_size: int) -> JepaTrainer:
    """A JepaTrainer without data loaders: only what pred_fn reads."""
    trainer = JepaTrainer.__new__(JepaTrainer)
    trainer.amp_dtype = None
    trainer.pooled_reg = make_reg(queue_size=queue_size)
    return trainer


def test_trainer_hook_updates_the_queue_only_in_training() -> None:
    trainer = bare_trainer(queue_size=64)
    encoder, predictor = nn.Conv2d(3, 8, 3, padding=1), nn.Conv2d(8, 8, 1)

    def loss_fn(x: torch.Tensor, y: torch.Tensor) -> dict:  # x, y: (B, C, 1, H, W)
        return {"loss": F.mse_loss(x, y)}

    batch = {"context": torch.randn(4, 3, 6, 6), "target": torch.randn(4, 3, 6, 6)}

    _, train_dict = trainer.pred_fn(batch, (encoder, predictor), loss_fn)
    encoder.eval()
    with torch.no_grad():
        _, val_dict = trainer.pred_fn(batch, (encoder, predictor), loss_fn)

    assert trainer.pooled_reg.queue.rows.shape == (8, 8)  # one training call, 2B = 8 rows
    assert train_dict["loss"].requires_grad
    assert {"pooled_var_term", "pooled_cov_term", "pooled_std_mean", "pooled_reg", "queue_fill"} <= set(val_dict)
    torch.testing.assert_close(val_dict["loss"], F.mse_loss(predictor(encoder(batch["context"])),
                                                              encoder(batch["target"])) + val_dict["pooled_reg"])
