"""End-to-end test of scripts/diagnostics.py on synthetic exports (pooled vectors + spatial tokens)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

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
    assert set(runs["run"]) == {"pooled", "tokens", "between_share"} and set(runs["plain"]) == {"pooled", "between_share"}
    assert runs["plain"]["between_share"] is None and 0 <= runs["run"]["between_share"] <= 1
    assert runs["run"]["pooled"]["rankme"] == 1.0
    assert runs["run"]["tokens"]["rankme"] > 0.9 * d
    assert runs["run"]["tokens"]["n"] == n * hw
    for name in ("t_val_spectrum", "t_val_dim_std", "t_val_tokens_spectrum", "t_val_tokens_dim_std"):
        assert (tmp_path / "out" / f"{name}.pdf").exists()


def test_run_dir_has_plot_ready_files(tmp_path: Path) -> None:
    g = np.random.default_rng(0)
    n, hw, d = 40, 4, 6
    y = np.stack([g.choice([-1.0, -3.0], n), g.choice([1.0, 5.0], n)], axis=1).astype(np.float32)
    np.savez(tmp_path / "run.npz", X_val=g.normal(size=(n, d)).astype(np.float32), y_val=y,
             ids_val=np.array([f"f.hdf5:0:{i}" for i in range(n)]))
    np.savez(tmp_path / "run_tokens.npz", Z_tokens_val=g.normal(size=(n * hw, d)).astype(np.float32))
    run_dir = tmp_path / "results" / "run" / "seed0"

    subprocess.run([sys.executable, "scripts/diagnostics.py", str(tmp_path / "run.npz"), "--out", str(tmp_path / "out"),
                    "--tag", "t", "--run-dir", str(run_dir)], cwd=REPO, check=True, capture_output=True)

    summary = json.loads((run_dir / "collapse.json").read_text())
    assert summary["pooled"]["n"] == n and summary["tokens"]["n"] == n * hw
    assert len(summary["pca_pooled_variance_share"]) == 2
    with np.load(tmp_path / "run.npz") as X, np.load(tmp_path / "run_tokens.npz") as Z:  # independent here, so > 1 is fine
        expected = X["X_val"].astype(np.float64).var(0).sum() / Z["Z_tokens_val"].astype(np.float64).var(0).sum()
    assert summary["between_share"] == pytest.approx(expected)
    for level in ("pooled", "tokens"):
        assert len(list(csv.DictReader(open(run_dir / f"spectrum_{level}.csv")))) == d
        assert len(list(csv.DictReader(open(run_dir / f"dim_std_{level}.csv")))) == d
    rows = list(csv.DictReader(open(run_dir / "pca_val.csv")))
    assert len(rows) == n and set(rows[0]) == {"id", "pc1", "pc2", "alpha", "zeta"}
    assert [float(r["alpha"]) for r in rows] == y[:, 0].tolist() and rows[0]["id"] == "f.hdf5:0:0"
