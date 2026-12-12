# Test receipt (score.py --test, run once)

The single test-set evaluation of this project so far. Model selected on val only, before this run
(results/epoch_curve.md: lowest val mean of linear and kNN MSE over pooledvc-s4's saved epochs).

- Encoder: pooledvc-s4 seed 0 after 6 of 15 epochs, `ConvEncoder_5.pth` of
  `active_matter-4frames-cnn-jepa-pooledvc-s4-seed0` (configs/pooledvc-s4.yaml, code at runs-v3b).
  Val: linear 0.2572, kNN 0.2717, mean 0.2644.
- Embeddings: `embeddings/pooledvc-s4-ep6-best-seed0.npz` (scripts/export_npz.py, eval mode, fp32, no input
  noise, global average pooling, d = 128), bit-identical on train, val and test to the screening export
  `embeddings/pooledvc-s4-ep6-seed0.npz` of the same weights.
- npz sha256: `f430e55d8ea9122b7090aa45e6223fc0be359f691820c66bb7997b7186614732`
- Command (2026-12-12 13:14): `python score.py --test embeddings/pooledvc-s4-ep6-best-seed0.npz`

Output:

```
MSE on test
file                      F  linear α  linear ζ  linear      λ   kNN α   kNN ζ     kNN   k
embeddings/pooledvc-s4-ep6-best-seed0.npz  4    0.1113    0.4552  0.2833     10  0.1372  0.5484  0.3428  10

receipt pooledvc-s4-ep6-best-seed0.npz  file f430e55d8ea9  score.py dfd130feadab  F 4  d 128  linear 0.2833  kNN 0.3428
```

## Submission file `3_People.npz` (2026-12-12 16:52)

`embeddings/3_People.npz` is a byte copy of `embeddings/pooledvc-s4-ep6-best-seed0.npz` (same sha256
`f430e55d8ea9...`), scored once more under the submission name so that the receipt line names it.
Command: `python score.py --test embeddings/3_People.npz`

```
MSE on test
file                      F  linear α  linear ζ  linear      λ   kNN α   kNN ζ     kNN   k
embeddings/3_People.npz   4    0.1113    0.4552  0.2833     10  0.1372  0.5484  0.3428  10

receipt 3_People.npz  file f430e55d8ea9  score.py dfd130feadab  F 4  d 128  linear 0.2833  kNN 0.3428
```
