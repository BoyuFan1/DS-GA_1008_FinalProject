"""End-to-end test of scripts/diagnostics.py on synthetic exports (pooled vectors + spatial tokens)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def test_pooled_and_token_reports(tmp_path: Path) -> None:
    g = np.random.default_rng(0)
    n, hw, d = 50, 9, 8
    # Tokens: full rank. Pooled: the spatial mean of a map whose content does not depend on the sample,
    # so the pooled vectors are identical: collapsed after pooling, not before.
    tokens = g.normal(size=(n * hw, d)).astype(np.float32)
    pooled = np.tile(g.normal(size=d), (n, 1)).astype(np.float32)
    np.savez(tmp_path / "run.npz", X_val=pooled)
    np.savez(tmp_path / "run_tokens.npz", Z_tokens_val=tokens)
    np.savez(tmp_path / "plain.npz", X_val=g.normal(size=(n, d)))

    subprocess.run([sys.executable, "scripts/diagnostics.py", str(tmp_path / "run.npz"), str(tmp_path / "plain.npz"),
                    "--out", str(tmp_path / "out"), "--tag", "t"], cwd=REPO, check=True, capture_output=True)

    runs = json.loads((tmp_path / "out" / "t_val.json").read_text())["runs"]
    assert set(runs["run"]) == {"pooled", "tokens"} and set(runs["plain"]) == {"pooled"}
    assert runs["run"]["pooled"]["rankme"] == 1.0
    assert runs["run"]["tokens"]["rankme"] > 0.9 * d
    assert runs["run"]["tokens"]["n"] == n * hw
    for name in ("t_val_spectrum", "t_val_dim_std", "t_val_tokens_spectrum", "t_val_tokens_dim_std"):
        assert (tmp_path / "out" / f"{name}.pdf").exists()
