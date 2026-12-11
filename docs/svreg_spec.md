# Spec: add SVReg as a fourth baseline (target: tag `runs-v2`)

Read `AGENTS.md` first. Reference: Ren, Wang, Hoang, Kuang, LeCun, "The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps", arXiv:2611.35007, Eq. (1).

## What SVReg is
Sliced variance regularization: a one-sided floor on the standard deviation of the embeddings along random unit directions.

    R_SVReg(Z) = E_u [ max(0, 1 - std(Z u))^2 ],   u ~ Uniform(unit sphere in R^d)

- `Z: (N, d)`, one row per sample. `Z u: (N,)`. `std` is over the N rows.
- Squared hinge, active only when the std along a direction is below 1.
- Restricting u to the coordinate axes gives (a squared form of) VICReg's variance term. SVReg also checks mixed directions, e.g. two coordinates that copy each other, without asking for decorrelation (no covariance term).
- The paper applies it to the encoder output **without stop-gradient**, added to the prediction loss with weight lambda (they tune lambda per task in the range 1-100). It does not use a projector.

## Implementation
1. New module `physics_jepa/criteria.py` (our criteria live here, AGENTS.md), function `svreg_loss(z, num_slices, eps=1e-4) -> scalar`:
   - Directions: `torch.randn(d, num_slices)` normalized per column, **resampled at every call** (learned from the SIGReg bug). Draw from torch's global RNG so runs are reproducible from the seed; directions must be on z's device and in fp32.
   - `std = sqrt(var(z @ U, dim=0, unbiased=True) + eps)`, shape `(num_slices,)`; loss = `mean(relu(1 - std)^2)`.
   - Shapes in the docstring. Computed in fp32 (same rule as the other regularizers under bf16).
2. Wire it in exactly like VICReg so that **the only difference between the VICReg and SVReg runs is the regularizer**:
   - same tensor and sample granularity as the baseline VICReg path (token rows `(B*T*H*W, C)`, same shuffling into `n_chunks=5`), applied to both predictions and targets, same prediction term with the same `sim_coeff`.
   - total loss = `sim_coeff * repr + svreg_coeff * (R(pred) + R(target)) / 2`. Mirror how VICReg combines its x and y terms; say in the report which form you used.
   - selected by config (e.g. `model.loss: svreg`), new keys `train.svreg_coeff` and `train.svreg_num_slices`. Defaults: `svreg_coeff: 40` (same weight as VICReg's std term, for parity; tuning comes later and is logged as a separate experiment), `svreg_num_slices: 256`.
   - log the SVReg term to W&B like the other loss terms.
3. `configs/svreg.yaml`: copy of `configs/vicreg.yaml` with only the loss selection and the two SVReg keys changed.

## Tests (`tests/test_criteria.py`), all on CPU
- Isotropic Gaussian `N(0, I)`, N = 20000, d = 128: loss close to 0.
- Same data scaled by 0.5: std is 0.5 in every direction, loss close to `(1 - 0.5)^2 = 0.25`.
- "Diagonal collapse" in d = 2: `z1 = z2`, each with variance 1. Every axis has std 1, so VICReg's variance term is 0, but SVReg is > 0 (directions near (1, -1)/sqrt(2) have std near 0). This test documents why SVReg exists.
- Constant Z: loss close to 1.
- Gradient flows to z; same seed gives the same loss.

## Do not break the other baselines
- The VICReg / SIGReg / noreg code paths must be byte-for-byte unchanged in behavior: only additions plus one dispatch branch. Show me `git diff runs-v1 -- physics_jepa` and confirm all existing tests still pass.
- The local GPU is busy with the baseline queue. A short GPU smoke test (about 50 steps of `configs/svreg.yaml`: loss finite and going down, SVReg term logged) is fine alongside it; nothing longer.

## Then
- Commit, tag `runs-v2`, push branch + tag. Tell me so I can ping the HPC teammate (SVReg seeds 0, 1, 2 on HPC).
- Append `svreg` seed 0 to the **local** queue after `noreg`, as a fallback for the Saturday video, with the same automatic export + val score + diagnostics.
