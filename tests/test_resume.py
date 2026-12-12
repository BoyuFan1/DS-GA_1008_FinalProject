"""Which config changes a resumed run accepts (physics_jepa/run_utils.resume_cfg_changes)."""
import copy

from physics_jepa.run_utils import resume_cfg_changes

SAVED = {"seed": 0, "dataset": {"num_frames": 4}, "model": {"loss": "vicreg"},
         "train": {"lr": 1e-3, "num_epochs": 15, "stop_after_epochs": 6}, "out_path": "a"}


def changed(**train: object) -> dict:
    cfg = copy.deepcopy(SAVED)
    cfg["train"].update(train)
    return cfg


def test_stop_after_epochs_may_change_on_resume() -> None:
    assert resume_cfg_changes(SAVED, changed(stop_after_epochs=None)) == []
    no_key = copy.deepcopy(SAVED)
    del no_key["train"]["stop_after_epochs"]
    assert resume_cfg_changes(SAVED, no_key) == []


def test_any_other_change_is_still_rejected() -> None:
    assert resume_cfg_changes(SAVED, changed(lr=2e-3)) == ["train"]
    assert resume_cfg_changes(SAVED, changed(num_epochs=30, stop_after_epochs=None)) == ["train"]
    assert resume_cfg_changes(SAVED, {**SAVED, "seed": 1}) == ["seed"]
    assert resume_cfg_changes(SAVED, {**SAVED, "model": {"loss": "svreg"}}) == ["model"]


def test_sections_outside_the_run_definition_are_ignored() -> None:
    assert resume_cfg_changes(SAVED, {**SAVED, "out_path": "b"}) == []
