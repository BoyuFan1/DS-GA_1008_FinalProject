"""SVReg (physics_jepa/criteria.py) on embeddings whose answer is known in closed form. CPU only."""
import pytest
import torch

from physics_jepa.criteria import svreg_loss, svreg_loss_3d

N, D, SLICES = 20000, 128, 256


@pytest.fixture
def gaussian() -> torch.Tensor:
    """Z ~ N(0, I): (N, D)."""
    return torch.randn(N, D, generator=torch.Generator().manual_seed(0))


def test_isotropic_gaussian_is_not_penalized(gaussian: torch.Tensor) -> None:
    assert svreg_loss(gaussian, SLICES).item() < 1e-3


def test_half_scale_gives_quarter(gaussian: torch.Tensor) -> None:
    # std is 0.5 along every direction, so every slice pays (1 - 0.5)^2
    assert svreg_loss(0.5 * gaussian, SLICES).item() == pytest.approx(0.25, abs=0.01)


def test_diagonal_collapse_is_caught_where_vicreg_variance_is_not() -> None:
    # z1 = z2 with unit variance: each axis has std 1 (VICReg's variance term is 0), but directions near
    # (1, -1)/sqrt(2) have std near 0. This is the case SVReg exists for.
    z1 = torch.randn(N, 1, generator=torch.Generator().manual_seed(0))
    z = torch.cat([z1, z1], dim=1)                                          # (N, 2)
    axis_std = z.std(dim=0)
    assert torch.relu(1 - axis_std).mean().item() < 0.01
    assert svreg_loss(z, SLICES).item() > 0.05


def test_constant_embedding_costs_one() -> None:
    assert svreg_loss(torch.ones(N, D), SLICES).item() == pytest.approx(1.0, abs=0.02)


def test_gradient_reaches_z() -> None:
    z = (0.5 * torch.randn(256, D)).requires_grad_()
    svreg_loss(z, SLICES).backward()
    assert z.grad is not None and z.grad.abs().sum() > 0


def test_same_seed_same_loss_and_fresh_directions_per_call(gaussian: torch.Tensor) -> None:
    z = 0.7 * gaussian[:500]
    torch.manual_seed(1)
    a = svreg_loss(z, SLICES)
    b = svreg_loss(z, SLICES)
    torch.manual_seed(1)
    assert svreg_loss(z, SLICES).item() == a.item()
    assert b.item() != a.item()                                             # directions redrawn at every call


def test_bf16_input_is_computed_in_fp32() -> None:
    z = torch.randn(512, D, dtype=torch.bfloat16)
    assert svreg_loss(z, SLICES).dtype == torch.float32


def test_3d_wrapper_combines_like_vicreg() -> None:
    # x, y: (B, C, T, H, W). loss = sim * mse + coeff * (R(x) + R(y)) / 2, averaged over chunks.
    x, y = torch.randn(4, 16, 1, 7, 7), 0.5 * torch.randn(4, 16, 1, 7, 7)
    out = svreg_loss_3d(x, y, sim_coeff=2.0, svreg_coeff=40.0, num_slices=64, n_chunks=5)
    assert set(out) == {"loss", "repr_loss", "svreg_loss", "svreg_loss_x", "svreg_loss_y"}
    assert out["svreg_loss_y"] > out["svreg_loss_x"]
    assert out["svreg_loss"].item() == pytest.approx(((out["svreg_loss_x"] + out["svreg_loss_y"]) / 2).item(), rel=1e-5)
    assert out["loss"].item() == pytest.approx((2 * out["repr_loss"] + 40 * out["svreg_loss"]).item(), rel=1e-5)
