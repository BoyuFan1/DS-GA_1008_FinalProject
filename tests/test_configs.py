"""The three baseline configs differ only in their anti-collapse settings and run_name."""
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from physics_jepa.utils.hydra import compose

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
ANTI_COLLAPSE = {"model.loss", "train.std_coeff", "train.cov_coeff", "train.bcs_coeff", "train.run_name"}


def flat(name: str) -> dict[str, object]:
    """configs/<name>.yaml composed by the training entry point -> {"a.b.c": value}."""
    cfg = OmegaConf.to_container(compose(str(CONFIGS / f"{name}.yaml")))

    def walk(node: object, prefix: str) -> dict[str, object]:
        if isinstance(node, dict):
            return {k: v for key, child in node.items() for k, v in walk(child, f"{prefix}{key}.").items()}
        return {prefix[:-1]: node}

    return walk(cfg, "")


@pytest.mark.parametrize("other", ["sigreg", "noreg"])
def test_only_anti_collapse_settings_differ(other: str) -> None:
    a, b = flat("vicreg"), flat(other)
    assert a.keys() == b.keys()
    assert {k for k in a if a[k] != b[k]} <= ANTI_COLLAPSE


def test_svreg_is_vicreg_with_another_regularizer() -> None:
    vicreg, svreg = flat("vicreg"), flat("svreg")
    assert svreg.keys() - vicreg.keys() == {"train.svreg_coeff", "train.svreg_num_slices"}
    assert vicreg.keys() <= svreg.keys()
    assert {k for k in vicreg if vicreg[k] != svreg[k]} == {"model.loss", "train.run_name"}
    assert svreg["model.loss"] == "svreg" and svreg["train.svreg_coeff"] > 0


def test_anti_collapse_settings() -> None:
    vicreg, sigreg, noreg = flat("vicreg"), flat("sigreg"), flat("noreg")
    assert sigreg["model.loss"] == "gaussian_matching" and sigreg["train.bcs_coeff"] > 0
    assert vicreg["model.loss"] == noreg["model.loss"] == "vicreg"
    assert vicreg["train.std_coeff"] > 0 and vicreg["train.cov_coeff"] > 0
    assert noreg["train.std_coeff"] == noreg["train.cov_coeff"] == 0


def test_fixes_and_run_bookkeeping_are_on() -> None:
    cfg = flat("vicreg")
    for key in ("train.fix_warmup", "train.fix_grad_accum", "train.bcs_resample", "train.resume"):
        assert cfg[key] is True
    assert isinstance(cfg["seed"], int)
    assert cfg["dataset.num_frames"] == 4


@pytest.mark.parametrize("variant", ["s1", "s2", "s3", "s4"])
def test_pooledvc_is_vicreg_plus_pooled_reg(variant: str) -> None:
    vicreg, ours = flat("vicreg"), flat(f"pooledvc-{variant}")
    pooled = {k for k in ours if k.startswith("train.pooled_reg.")}
    assert ours.keys() - vicreg.keys() == pooled | {"train.stop_after_epochs"} and vicreg.keys() <= ours.keys()
    expected = {"train.run_name"} | ({"train.std_coeff", "train.cov_coeff"} if variant == "s2" else set())
    assert {k for k in vicreg if vicreg[k] != ours[k]} == expected
    assert ours["train.pooled_reg.coeff"] == 45 and ours["train.stop_after_epochs"] is None
    assert ours["train.pooled_reg.enabled"] is True and ours["train.run_name"] == f"pooledvc-{variant}"
    assert ours["train.pooled_reg.use_cov"] is (variant != "s3")
    assert ours["train.pooled_reg.queue_size"] == (0 if variant == "s4" else 2048)
    if variant == "s2":
        assert ours["train.std_coeff"] == ours["train.cov_coeff"] == 0


@pytest.mark.parametrize("variant, key, value", [("s5", "train.pooled_reg.cov_mode", "corr"),
                                                  ("s6", "train.pooled_reg.cov_coeff", 25),
                                                  ("s7", "train.pooled_reg.coeff", 13.5)])
def test_pooledvc_s5_to_s7_change_one_setting_of_s1(variant: str, key: str, value: object) -> None:
    s1, ours = flat("pooledvc-s1"), flat(f"pooledvc-{variant}")
    assert ours.keys() - s1.keys() <= {key} and s1.keys() <= ours.keys()
    assert {k for k in ours if s1.get(k) != ours[k]} == {"train.run_name", key}
    assert ours[key] == value and ours["train.run_name"] == f"pooledvc-{variant}"
