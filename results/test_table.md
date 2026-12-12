# Test table (seed 0, one `score.py --test` per encoder; for the report)

Each method enters at its best epoch by **val** mean = (linear + kNN) / 2 over its saved epochs
(`results/epoch_curve.md`), the same rule for every method. These epochs were frozen before any of these test runs
(VICReg 8, SIGReg 10, SVReg 15, No reg. 8, Ours 6). Every encoder was scored on test exactly once. One seed only: no claim
of a difference before seeds 1-2 (docs/hpc_task.md, last section).

MSE on test, z-scored targets, frozen encoder, `score.py` (sha256 prefix `dfd130feadab`), d = 128, F = 4 frames.

| method | epoch | linear α | linear ζ | **linear** | kNN α | kNN ζ | **kNN** | mean | val mean |
|---|---|---|---|---|---|---|---|---|---|
| Ours (pooled VC) | 6 | 0.1113 | 0.4552 | **0.2833** | 0.1372 | 0.5484 | **0.3428** | 0.31305 | 0.2644 |
| VICReg | 8 | 0.1499 | 0.4538 | **0.3018** | 0.1836 | 0.4405 | **0.3121** | 0.30695 | 0.2714 |
| SIGReg | 10 | 0.1706 | 0.4229 | **0.2967** | 0.3336 | 0.4545 | **0.3941** | 0.34540 | 0.3027 |
| SVReg | 15 | 0.1316 | 0.3576 | **0.2446** | 0.5613 | 0.5532 | **0.5572** | 0.40090 | 0.3967 |
| No reg. | 8 | 0.1555 | 0.4149 | **0.2852** | 0.3164 | 0.3269 | **0.3217** | 0.30345 | 0.2910 |

mean = (linear + kNN) / 2, computed here from the two printed values. val mean: from `results/epoch_curve.md`.

## Provenance

| method | encoder (`<JEPA_CKPT_DIR>/active_matter-4frames-cnn-jepa-<run>-seed0/`) | embeddings | npz sha256 | test run |
|---|---|---|---|---|
| Ours (pooled VC) | `pooledvc-s4`, `ConvEncoder_5.pth` | `embeddings/pooledvc-s4-ep6-best-seed0.npz` | `f430e55d8ea9122b7090aa45e6223fc0be359f691820c66bb7997b7186614732` | 2026-12-12 13:14 (`results/test_receipt.md`, the submission; not rerun) |
| VICReg | `vicreg`, `ConvEncoder_7.pth` | `embeddings/vicreg-ep8-seed0.npz` | `1655742d29d95fb9c98b891bdaec917d6be398e1fadef3666d7ca87cb6fc0fde` | 2026-12-12 16:20 |
| SIGReg | `sigreg`, `ConvEncoder_9.pth` | `embeddings/sigreg-ep10-seed0.npz` | `d720fe9e03719b554819a51afee2ae605676ad53d76d00895e9654b1d818b9f9` | 2026-12-12 16:20 |
| SVReg | `svreg`, `last.pt` (15 epochs) | `embeddings/svreg-seed0.npz` | `8601b2278aecb576f11fab214d9127ffae56022df5bcd0e65a04122b5b82d148` | 2026-12-12 16:20 |
| No reg. | `noreg`, `ConvEncoder_7.pth` | `embeddings/noreg-ep8-seed0.npz` | `5fefdc09c53abdb57775a6c686ad05d684ca09b377fd3a15e64fed2d159fca9c` | 2026-12-12 16:20 |

All embeddings: `scripts/export_npz.py` (eval mode, fp32, no input noise, global average pooling). The four new
ones are the exports of the per-epoch curve (`scripts/epoch_curve.py`) and the 15-epoch pipeline (SVReg); before
the test runs, `python score.py <npz>` on val reproduced the val numbers in their `results/<run>/seed0/probe.json`
exactly. Command, from the repo root: `python score.py --test embeddings/<npz>`.

## Receipt lines

```text
receipt pooledvc-s4-ep6-best-seed0.npz  file f430e55d8ea9  score.py dfd130feadab  F 4  d 128  linear 0.2833  kNN 0.3428
receipt vicreg-ep8-seed0.npz  file 1655742d29d9  score.py dfd130feadab  F 4  d 128  linear 0.3018  kNN 0.3121
receipt sigreg-ep10-seed0.npz  file d720fe9e0371  score.py dfd130feadab  F 4  d 128  linear 0.2967  kNN 0.3941
receipt svreg-seed0.npz  file 8601b2278aec  score.py dfd130feadab  F 4  d 128  linear 0.2446  kNN 0.5572
receipt noreg-ep8-seed0.npz  file 5fefdc09c53a  score.py dfd130feadab  F 4  d 128  linear 0.2852  kNN 0.3217
```
