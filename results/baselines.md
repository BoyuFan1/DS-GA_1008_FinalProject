# Baseline results (val)

Written by `scripts/run_pipeline.py`, one row per run, in the order the runs finished.
Probes: `python score.py <npz>` (val only; Ridge and kNN on z-scored labels, MSE of alpha and zeta,
hyperparameters picked on val). Embeddings: final encoder, eval mode, no input noise, global average
pooling (d = 128). Collapse: `analysis/collapse.py` on val, pooled vectors (N = 1,776) and spatial
tokens (N = 1,776 x 196); dead = std <= 1e-3 x max std; between share = sum of pooled variances / sum of
token variances (the between-window part of the token variance). Hours and peak memory from the run's metrics.jsonl.

Commit column: `+dirty` means tracked files had uncommitted changes. The random_init row says `f7e93fd+dirty` because the check then also counted untracked files (new results) and an uncommitted doc; its code was identical to tag `runs-v1` (`git diff runs-v1` empty for physics_jepa, scripts, configs, analysis, score.py). Per-run plot-ready files: `results/<run>/seed<seed>/`. The between share column (and between_share in those collapse.json) was added after these five rows were written, computed from the same exported embeddings with `analysis.collapse.between_share`; their commit column still names the code that produced the rest of the row.

| run | seed | epochs | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | RankMe pooled | RankMe tokens | between share | dead pooled | std max / median pooled | std max / median tokens | val loss | GPU h | peak GB | commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random_init | 0 | 0 | 0.4824 | 0.6862 | 0.5843 | 0.1446 | 0.6042 | 0.3744 | 36.60 | 70.86 | 0.0180 | 0 | 0.155 / 0.0689 | 1.06 / 0.527 | - | - | - | f7e93fd+dirty |
| vicreg | 0 | 15 | 0.1555 | 0.4612 | 0.3083 | 0.1747 | 0.3486 | 0.2616 | 61.88 | 127.52 | 0.0041 | 0 | 0.124 / 0.0619 | 1.04 / 1.03 | 5.4312 | 2.78 | 7.3 | 5f4f69b |
| sigreg | 0 | 15 | 0.1458 | 0.3407 | 0.2433 | 0.3228 | 0.4453 | 0.3841 | 1.92 | 4.12 | 0.0797 | 0 | 0.851 / 0.053 | 3.02 / 0.188 | 0.6731 | 2.62 | 7.6 | 3021514 |
| noreg | 0 | 15 | 0.2113 | 0.5352 | 0.3732 | 0.2678 | 0.3466 | 0.3072 | 54.57 | 71.38 | 0.0007 | 0 | 5.83e-05 / 1.15e-05 | 0.00134 / 0.000586 | 0.0000 | 2.73 | 7.3 | 67eb65f |
| svreg | 0 | 15 | 0.1345 | 0.3760 | 0.2553 | 0.5492 | 0.5270 | 0.5381 | 8.20 | 16.45 | 0.0361 | 0 | 0.871 / 0.324 | 4.39 / 1.8 | 0.1038 | 2.65 | 7.3 | 7ee1560 |
