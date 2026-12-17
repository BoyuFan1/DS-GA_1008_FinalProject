# Between-window variance share on val, seeds 0-2

Written by `scripts/between_share_seeds.py` (analysis only: no training, no `--test`).
share = sum over dims of the pooled (per-window) variance / sum over dims of the per-position token
variance, the definition of `scripts/variance_split.py` (`analysis.collapse.variance_split`); val split,
read from `dim_std_pooled.csv` / `dim_std_tokens.csv` of each results folder (no new export). Each method at
its frozen seed-0 best epoch. Seed 0: `results/<method>-ep<E>/seed0/` (E = 15: `results/<method>/seed0/`);
seeds 1-2: `results/<method>-ep<E>-local/seed<k>/`. ± is the sample std over the 3 seeds (n - 1).
Seed 0 reproduces Table 1 (VICReg 0.0052, Ours 0.0915) to 0.0001.

## Between-window share

| method | epoch | seed 0 | seed 1 | seed 2 | mean ± std |
|---|---|---|---|---|---|
| VICReg | 8 | 0.0052 | 0.0058 | 0.0054 | **0.0054 ± 0.0003** |
| Ours (pooled VC) | 6 | 0.0915 | 0.1061 | 0.1056 | **0.1010 ± 0.0083** |
| No reg. | 8 | 0.0074 | 0.0056 | 0.0008 | **0.0046 ± 0.0034** |
| SIGReg | 10 | 0.0660 | 0.5797 | 0.0998 | **0.2485 ± 0.2873** |
| SVReg | 15 | 0.0361 | 0.0351 | 0.0379 | **0.0364 ± 0.0014** |

SIGReg seed 1 is the outlier: from epoch 10 on its pooled RankMe is 1.7-1.8 (results/epoch_curve-local-seed1.md),
so its large share is variance on about one pooled direction, not a spread over many dims.

## Median of the pooled per-dim std (val)

Median over the 128 dims of `dim_std_pooled.csv` (population std of each dim of the pooled embedding).

| method | epoch | seed 0 | seed 1 | seed 2 | mean ± std |
|---|---|---|---|---|---|
| No reg. | 8 | 0.000138 | 0.000118 | 4.88e-05 | **0.000101 ± 4.67e-05** |
| VICReg | 8 | 0.068 | 0.0749 | 0.072 | **0.0716 ± 0.00349** |
