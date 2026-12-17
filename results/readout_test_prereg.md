# Pre-registration: readouts on test (39 scores)

Committed **before** any test feature of these encoders was computed and before any of these files was scored.
Written Dec 17, 2026. Post hoc: after the Dec 12 submission. The submission (`embeddings/3_People.npz`, Ours ep 6
seed 0, mean readout) and its receipt are unchanged, and nothing here replaces it.

## Why

The readout analysis (`results/readout_ablation.md`, A3 and A3b) is on val only. This checks on test, once, whether
the val finding holds: the per-channel spatial std carries information that the mean (global average pooling, the
submission's readout) averages away. No training, no change to any encoder, epoch, probe or `score.py`.

## The 39 scores: 13 feature sets x 3 readouts

| # | feature set | seeds | encoder |
|---|---|---|---|
| 1 | Input statistics (no encoder) | - | statistics of the encoder input (11 fields x 4 frames over 224 x 224) |
| 2-4 | Random init | 0, 1, 2 | `configs/vicreg.yaml` encoder after `seed_everything(k)`, untrained |
| 5-7 | VICReg ep 8 | 0, 1, 2 | `vicreg-seed<k>/ConvEncoder_7.pth` |
| 8-10 | Ours (pooledvc-s4) ep 6 | 0, 1, 2 | `pooledvc-s4-seed<k>/ConvEncoder_5.pth` |
| 11 | No reg. ep 8 | 0 | `noreg-seed0/ConvEncoder_7.pth` |
| 12 | SIGReg ep 10 | 0 | `sigreg-seed0/ConvEncoder_9.pth` |
| 13 | SVReg ep 15 | 0 | `svreg-seed0/last.pt` |

Checkpoints in `<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-<run>/`. Epochs are the ones frozen on val
(`results/epoch_curve.md`), the same as in `results/test_table.md`.

Readouts of the 128 x 14 x 14 feature map (for the input: of each of the 44 field-frame channels over the grid):

| readout | features | d (encoder / input) |
|---|---|---|
| mean | per-channel spatial mean = global average pooling | 128 / 44 |
| std | per-channel population std over the spatial positions | 128 / 44 |
| mean + std | both | 256 / 88 |

## Procedure (fixed now)

1. One pass of `scripts/export_stats.py --splits train val test` over all 13 feature sets (eval mode, fp32,
   deterministic, no input noise); command printed by `python scripts/readout_test.py --print-export`.
2. `python scripts/readout_test.py`: one score.py file per feature set and readout
   (`embeddings/readout_test/<name>_<mean|std|mean_std>.npz`, train / val / test), then:
3. Sanity check first: the mean readout of the five seed-0 encoders (Ours, VICReg, SIGReg, SVReg, No reg.) is scored
   with `python score.py --test` and must reproduce `results/test_table.md` (linear and kNN, both targets) to 1e-4.
   If any differs: stop, report, score nothing else.
4. The other 34 files: one `python score.py --test` call.
5. Each of the 39 files is scored exactly once, with the unmodified `score.py` (sha256 prefix `dfd130feadab`). The
   probe settings (Ridge penalty, k) are chosen on val inside score.py, as for every other number.
6. Every score is reported in `results/readout_test.md`: linear, kNN and mean = (linear + kNN) / 2 per row; mean ±
   sample std over seeds 0-2 for Random init, VICReg and Ours. Nothing is changed, dropped or re-run afterwards,
   whatever the result.

Not changed: `score.py`, `results/test_*.md`, `embeddings/3_People.npz`, any seed-0 results folder.
