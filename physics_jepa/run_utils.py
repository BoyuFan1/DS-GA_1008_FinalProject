"""Run bookkeeping for the training loop: seeding, resumable data order, checkpoints, compute info.

Kept out of the baseline files so that `git diff baseline` only shows the call sites.
"""
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Sampler

LAST_CHECKPOINT = "last.pt"


def seed_everything(seed: int | None, deterministic: bool = False, benchmark: bool = False) -> int:
    """Seed python, numpy and torch (CPU + CUDA); draw and return a seed if none is given.

    benchmark lets cuDNN time several convolution algorithms and keep the fastest (input shapes are fixed here).
    """
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little") % 2**31
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark
    return seed


class EpochSeededSampler(Sampler[int]):
    """Random permutation of range(n), fixed by (seed, epoch), that can start part-way through.

    The permutation of epoch e is randperm(n) under a generator seeded with seed + e, so a resumed
    run sees exactly the samples the interrupted run would have seen.
    """

    def __init__(self, n: int, seed: int) -> None:
        self.n = n
        self.seed = seed
        self.epoch = 0
        self.start = 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        """Select the permutation of `epoch` and skip its first `start` samples."""
        self.epoch = epoch
        self.start = start

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(self.n, generator=g)[self.start:].tolist())

    def __len__(self) -> int:
        """Full epoch length, so schedules computed from len(loader) do not depend on resuming."""
        return self.n


def rng_state() -> dict[str, Any]:
    """All global RNG states (python, numpy, torch CPU, torch CUDA)."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(state: dict[str, Any], path: Path) -> None:
    """Write atomically (temp file + rename), so a preemption mid-write keeps the previous checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


RESUMABLE_CFG_KEYS = ("dataset", "model", "train", "seed")
# Settings a run may change when it is resumed: stop_after_epochs, so a screening run that stopped early
# continues on the same schedule to the end ("promotion").
RESUME_FREE_TRAIN_KEYS = ("stop_after_epochs",)


def resume_cfg_changes(saved: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Top-level sections of RESUMABLE_CFG_KEYS that differ between a checkpoint's config and the current
    one (plain dicts), ignoring RESUME_FREE_TRAIN_KEYS (absent counts as null)."""
    def comparable(cfg: dict[str, Any], key: str) -> Any:
        section = cfg.get(key)
        if key == "train" and isinstance(section, dict):
            return {k: v for k, v in section.items() if k not in RESUME_FREE_TRAIN_KEYS}
        return section
    return [k for k in RESUMABLE_CFG_KEYS if comparable(saved, k) != comparable(current, k)]


def load_checkpoint(path: Path) -> dict[str, Any]:
    # weights_only=False: the checkpoint holds RNG states (numpy tuples); we only load our own files.
    return torch.load(path, map_location="cpu", weights_only=False)


def git_info() -> dict[str, Any]:
    """Commit hash and whether the working tree has uncommitted changes."""
    repo = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": None}
    return {"git_commit": commit, "git_dirty": dirty}


def compute_info(amp: str | None, seed: int, deterministic: bool, cudnn_benchmark: bool) -> dict[str, Any]:
    """Static facts needed for the compute accounting of a run."""
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu_name": props.name,
        "gpu_mem_gb": round(props.total_memory / 1024**3, 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "mixed_precision": amp or "off",
        "seed": seed,
        "deterministic": deterministic,
        "cudnn_benchmark": cudnn_benchmark,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        **git_info(),
    }


def peak_memory_gb() -> float:
    """Peak memory allocated by tensors on the current GPU since the process started."""
    return torch.cuda.max_memory_allocated() / 1024**3


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """One metrics record per line: a local log that does not depend on W&B."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
