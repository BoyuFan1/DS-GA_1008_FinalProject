"""SIGReg slice sampling: fixed slices (baseline) vs. fresh slices every call (train.bcs_resample)."""
import torch

from physics_jepa.model import BCS, vicreg_loss_bcs


def _views(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Two views x, y: (B, C, T, H, W) = (16, 4, 1, 2, 2)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(16, 4, 1, 2, 2, generator=g), torch.randn(16, 4, 1, 2, 2, generator=g)


def test_without_module_the_slices_never_change() -> None:
    x, y = _views(0)
    first = vicreg_loss_bcs(x, y, sim_coeff=1.0, bcs_coeff=1.0, num_slices=8)["bcs_loss"]
    second = vicreg_loss_bcs(x, y, sim_coeff=1.0, bcs_coeff=1.0, num_slices=8)["bcs_loss"]
    assert torch.equal(first, second)


def test_persistent_module_resamples_every_call() -> None:
    x, y = _views(0)
    bcs = BCS(num_slices=8)
    first = vicreg_loss_bcs(x, y, sim_coeff=1.0, bcs_coeff=1.0, num_slices=8, bcs=bcs)["bcs_loss"]
    second = vicreg_loss_bcs(x, y, sim_coeff=1.0, bcs_coeff=1.0, num_slices=8, bcs=bcs)["bcs_loss"]
    assert bcs.step == 2
    assert not torch.equal(first, second)


def test_step_zero_reproduces_the_baseline_slices() -> None:
    x, y = _views(1)
    baseline = vicreg_loss_bcs(x, y, sim_coeff=1.0, bcs_coeff=1.0, num_slices=8)["bcs_loss"]
    fresh = vicreg_loss_bcs(x, y, sim_coeff=1.0, bcs_coeff=1.0, num_slices=8, bcs=BCS(num_slices=8))["bcs_loss"]
    assert torch.equal(baseline, fresh)
