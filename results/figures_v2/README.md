# figures_v2

Report and slide figures, all on **val**, seed 0 (`score.py --test` was run once, only on Ours ep 6; see
`results/test_receipt.md`). Every run is the encoder saved after the given number of epochs of the same
15-epoch schedule; the baselines enter at their best epoch by val mean = (linear + kNN) / 2, the rule of
`results/epoch_curve.md`.

| label in the figures | results folder | epochs | why this epoch |
|---|---|---|---|
| Random init | `random_init` | 0 | untrained encoder, reference |
| VICReg (ep 8) | `vicreg-ep8` | 8 | best val mean |
| SIGReg (ep 10) | `sigreg-ep10` | 10 | best val mean |
| SVReg | `svreg` | 15 | best val mean (the last epoch) |
| No reg. (ep 8) | `noreg-ep8` | 8 | best val mean |
| Ours (ep 6) | `pooledvc-s4-ep6` | 6 | best val mean; the submitted checkpoint |
| Ours (ep 15) | `pooledvc-s4` | 15 | end of the schedule |

A label without "(ep k)" is the 15-epoch encoder. "Ours" is pooled VC (config `configs/pooledvc-s4.yaml`).

## Files

| file | what |
|---|---|
| `probe_mse` | linear and kNN probe MSE on α and ζ; random init as reference lines |
| `epoch_curve_slides` | val mean over epochs per method, star at the best epoch (slide version of `results/epoch_curve.png`) |
| `epoch_curve_baselines` | the same with the 4 baselines only (VICReg, SIGReg, SVReg, No reg.) |
| `variance_split` | token variance split by the law of total variance: within- vs between-window variance over epochs 2-15 per method (star: best epoch, gray: random init), with a zoom on the methods that keep their scale |
| `variance_split_slides` | slide version of `variance_split`: VICReg, Ours and random init only, one zoomed panel, 1% and 10% lines |
| `rankme` | effective rank (RankMe) of pooled and token embeddings |
| `spectrum_pooled` | singular value spectrum of the pooled embeddings |
| `dim_std_pooled` | per-dimension std of the pooled embeddings |
| `pca_alpha`, `pca_zeta`, `pca_time` | 2-D PCA of the pooled embeddings colored by α, ζ, time |

Each comes as PNG and PDF.

## Colors

One color per method in every figure: VICReg #257de0, SIGReg #f47230, No reg. #00b894, SVReg #6a4ce2,
Ours #c2185b (Ours ep 15, when both Ours runs are shown: #e994c8), random init gray.

## Commands

From the repo root, with `PYTHONPATH` set to it (`epoch_curve.py` also needs `THE_WELL_DATA_DIR` and
`JEPA_CKPT_DIR`):

```bash
python scripts/make_figures_v2.py --out results/figures_v2 --runs random_init vicreg-ep8 sigreg-ep10 svreg noreg-ep8 pooledvc-s4-ep6 pooledvc-s4
python scripts/epoch_curve.py --methods noreg   # every epoch already evaluated: only rewrites the table and both curve figures
python scripts/variance_split.py                # from the dim_std csvs of every evaluated epoch; no GPU
```
