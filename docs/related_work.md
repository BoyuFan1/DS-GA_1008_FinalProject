# Related work scan (Dec 10, 2026)

"Read" = I read the paper's text; "abstract" = only the abstract/summary. Verify numbers against the papers before citing them in the report.

## Directly about anti-collapse criteria

- **SVReg / Slow SVReg**: Ren, Wang, Hoang, Kuang, LeCun. *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps.* arXiv:2611.35007 (Nov 2026). [read: project page]
  SVReg = E_u[max(0, 1 - std(Z u))^2] over random unit directions u (one-sided floor on every direction). Good latent geometry, but can drop slow, hard-to-predict factors; Slow SVReg adds a slowness term on a few channels + a gated residual predictor. Yann's "new favorite" per the course announcement.
- **LeJEPA Features Are Not Isotropic, and Should Not Be** (PolarReg): Das, Chaudhari (UPenn). arXiv:2611.31216 (Nov 2026). [read]
  1) SIGReg is weak: with d=64, b=256 it accepts batches whose embeddings span only 48 or even 32 dims as "isotropic". More slices do not help; larger batches do; it gets weaker as d grows. 2) The isotropic target is too strict: the alignment term makes magnitude depend on direction (ambiguous samples get small norm), which an isotropic Gaussian forbids. 3) PolarReg: match only the marginals, norm ~ chi_d and pairwise cosine ~ the uniform-sphere distribution, each with a sorted 1D Wasserstein loss. Faster/better than SIGReg on ImageNet with no tuning.
- **lambda-JEPA: spectral anti-collapse regularization**. arXiv:2609.35288 (ISTA). [abstract]
- **VISReg: Variance-Invariance-Sketching Regularization**. arXiv:2606.02572. [abstract] (Wasserstein version of SIGReg's slices, per the PolarReg paper.)
- **SADL: demand-supply geometry of representation collapse**. arXiv:2611.21596. [abstract]
- **LocaLeJEPA: maximum-entropy representations under geometric priors**. arXiv:2610.28458. [abstract]
- **Score-based entropy maximization for collapse prevention**. arXiv:2611.11379. [abstract]
- **Drive vs. Decay: training dynamics of JEPAs**. arXiv:2610.02344. [abstract] (stability theory, relevant to the "training dynamics instead of a regularizer" question.)
- **DSReg**: Zheng, Klindt, Balestriero, Schoelkopf. arXiv:2610.09457 (in the course reading list). [read]
  Post-hoc *rotation* of a LeJEPA representation that makes each coordinate one world latent (sparsity of the dependency Jacobian). A rotation loses no information and keeps Euclidean distances, so it should barely move our linear/kNN scores (score.py standardizes each dim first, so not exactly zero). Useful for analysis/interpretability, not for the leaderboard.

## What JEPA objectives keep or drop

- **Predictive objectives discard exogenous control-relevant features**. arXiv:2606.30068. [read]
  JEPA drops features that are temporally *unpredictable* even if relevant, while effective rank stays high ("selective dropping" vs collapse). Their protocol (probe + effective rank side by side) is a good template for our analysis. Note: our alpha/zeta are constant within a trajectory and govern the dynamics, so they are predictable and useful for prediction, the opposite of their failure case.
- **PhyLatent**. arXiv:2608.05720. [read]
  "Global non-collapse is not enough": a non-collapsed latent can still merge distinct physical states. Their fix uses physical-state supervision, which our rules forbid for the encoder, but the diagnosis is citable.
- **MotionJEPA: preventing temporal feature collapse**. arXiv:2609.23881. [abstract]

## JEPA on physics / PDE data

- **Baseline**: Qu et al. *Representation Learning for Spatiotemporal Physical Systems.* arXiv:2603.13227. [read]
- **PDE-JEPA** (ZJU). arXiv:2609.34715. [read] JEPA features encode governing parameters better than reconstruction (frozen-encoder parameter probes), but are not automatically good for rollout. Uses an EMA target, not a variance regularizer.
- **Readable Is Not Steerable: pre-registered tests of physical structure in learned fluid representations**. arXiv:2611.05577. [abstract]

## Open question for our setup (from reading the above)
PolarReg shows batch-statistics regularizers get weak at small batch size. Our config uses **micro-batch 8** with gradient accumulation to 256. If the anti-collapse term is computed per micro-batch of 8 samples, its statistics are very noisy and SIGReg in particular is nearly blind. Check in the code (phase 1, step 2).
