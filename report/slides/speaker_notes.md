# Speaker notes

Generated from the slide deck (report/slides/video_slides.pdf). Main talk: slides 1-11, about 220 s;
everything after the Appendix divider is for questions and the report.

## 1. Keeping a JEPA from collapsing on active matter

*DS-GA 1008 Deep Learning · Final project · Fall 2026*

About 5 seconds (Part 1 of 5, with the next slide: 40 s).

SAY: “Hi, we are [team name]. Our project is about keeping a JEPA from collapsing on the active_matter physics simulations. In five parts: the problem, our setup, what goes wrong with each baseline, our own idea, and next steps.”

Before recording: fill in the team name, the member names, and the bracketed parts on the “Our criterion” slide.

## 2. JEPA: predict the future in embedding space

*Part 1 of 5 · Problem*

About 35 seconds. Part 1 (Problem) = cover 5 s + this slide 35 s = 40 s.

SAY: “A JEPA has two parts. The encoder f turns a short clip of the simulation into an embedding, a list of numbers. The predictor g takes the embedding of the past four frames and predicts the embedding of the next four. Training makes that prediction error small. The catch: if f sends every clip to the same vector, the error is exactly zero and the representation is useless. That is collapse. So a JEPA adds an anti-collapse term, lambda times R of Z, to the loss. Choosing R is our project, and the rest of the talk is about what each choice of R really does.”

IF ASKED why predict embeddings instead of pixels: predicting every pixel spends the model’s capacity on unpredictable detail; predicting embeddings lets the encoder keep only what is predictable, like the physical parameters. See the appendix slide “JEPA in plain words”.

Numbers: the course brief gives ~2.1M parameters for the encoder and ~0.8M for the predictor (~2.9M total).

The math on this slide is typeset with LaTeX (rendered to vector paths), so it looks the same in the PDF and online.

## 3. One dataset, one small JEPA, two frozen probes

*Part 2 of 5 · Setup*

About 40 seconds (all of Part 2).

SAY: “Our data is active_matter from The Well: simulations of rod-like active particles in a fluid, with eleven physical channels. A sample is eight frames: four we see and four we predict. Each simulation is run with two physical constants, alpha and zeta, which the encoder never sees during training. The model is the course’s small convolutional JEPA. To evaluate, we freeze it, average its 14 by 14 feature map into one 128-number vector, and fit a linear and a k-nearest-neighbour regressor for alpha and zeta. Lower error is better, and an untrained random encoder gives us the floor.”

BACKGROUND (appendix “The data”): α = active dipole strength (5 values, −5 to −1), ζ = steric alignment (9 values, 1 to 17). A window is 8 consecutive frames; each 81-frame trajectory gives 74 windows. Train 175 trajectories, val 24, test 26.

Batch 256 = micro-batches of 8, with gradients accumulated over 32 of them. This detail matters for SIGReg later.

## 4. Same pipeline, four choices of R(Z)

*Part 3 of 5 · Baseline diagnosis*

About 20 seconds. Part 3 (Baseline diagnosis, 70 s) = this slide 20 + probe results 20 + rank 15 + scale 10 + takeaway 5.

SAY: “We compare four choices of R. No regularizer, as the control. VICReg keeps every channel’s spread at one and decorrelates the channels. SIGReg pushes random projections toward a Gaussian. SVReg puts VICReg’s floor on random directions. Note the third column: SIGReg, as the baseline code applies it, sees only eight samples per step.”

TERMS: a “token row” is the 128 numbers at one of the 14 × 14 positions of one sample’s feature map. One micro-batch = 8 samples × 196 positions = 1,568 rows, shuffled into 5 chunks of ~314. SIGReg instead flattens each sample’s whole map (14 × 14 × 128 = 25,088 numbers) into one vector, so its batch is 8 vectors.

Each method’s full definition is in the appendix (one slide each).

## 5. No single method wins both probes

*Part 3 of 5 · Baseline diagnosis*

About 20 seconds.

SAY: “The probe errors: alpha on top, zeta below; solid bars linear, hatched kNN, dashed lines the random encoder. No single method wins both probes: SIGReg has the best linear error, VICReg the best kNN. SVReg’s kNN is worse than random. And a random encoder with kNN already predicts alpha best. So let’s look at collapse.”

HOW TO READ THE FIGURE (appendix has more): one group of bars per method; the title says “val, seed 0”: single runs, so no error bars yet. Once seeds 1 and 2 land, re-running scripts/make_figures.py adds error bars and one dot per seed.

EXACT NUMBERS (val, seed 0; linear α / ζ / mean, kNN α / ζ / mean):
VICReg 0.1555 / 0.4612 / 0.3083, 0.1747 / 0.3486 / 0.2616
SIGReg 0.1458 / 0.3407 / 0.2433, 0.3228 / 0.4453 / 0.3841
No reg. 0.2113 / 0.5352 / 0.3732, 0.2678 / 0.3466 / 0.3072
SVReg 0.1345 / 0.3760 / 0.2553, 0.5492 / 0.5270 / 0.5381
Random init 0.4824 / 0.6862 / 0.5843, 0.1446 / 0.6042 / 0.3744

CAREFUL: one seed only. Don’t call a difference real until seeds 1 and 2 agree.

## 6. SIGReg and SVReg keep only a few directions

*Part 3 of 5 · Baseline diagnosis*

About 15 seconds.

SAY: “Left, the spectrum: how much variance each direction carries. SIGReg puts almost everything on one direction, SVReg on about ten, while VICReg spreads over all of them. Right, RankMe counts the directions in use: 62 for VICReg, under 2 for SIGReg, 8 for SVReg. That is dimensional collapse.”

HOW TO READ THE LEFT FIGURE: x = direction k, from most to least variance; y = σk / σ1 on a log scale (each curve divided by its own largest value, so it compares shapes, not sizes). A cliff = collapse. Exact: σ2/σ1 is 0.025 for SIGReg (0.72 VICReg, 0.65 SVReg, 0.61 no reg., 0.73 random init). First k below 1%: SIGReg 4, SVReg 13, random init 82, no reg. 120, VICReg never (smallest 1.1%).

WHAT RANKME IS (appendix “Collapse metrics”): take the singular values of the centered embedding matrix, normalize them to sum to 1, and take exp of their entropy. All variance in one direction gives 1; equal variance in all 128 gives 128.

EXACT NUMBERS (RankMe pooled / tokens): random init 36.6 / 70.9, VICReg 61.9 / 127.5, SIGReg 1.92 / 4.12, no reg. 54.6 / 71.4, SVReg 8.20 / 16.45. SIGReg PC1 share of variance: 99.91%. The RankMe axis is log scale (base 2): equal steps mean doubling.

No reg. looks healthy on both plots only because they ignore scale: see the next slide.

## 7. No regularizer: the embeddings shrink to almost a point

*Part 3 of 5 · Baseline diagnosis*

About 10 seconds.

SAY: “Without a regularizer, every dimension shrinks to about ten to the minus five, and the prediction loss hits zero: the shortcut. Its probes still work only because score.py rescales each dimension.”

HOW TO READ THE FIGURE: each line is one method; x = the 128 dimensions sorted from widest to narrowest; y = their standard deviation over the val set, on a log scale. A line far below the others = collapse in scale.

EXACT NUMBERS (median / max std, pooled): random init 0.069 / 0.155, VICReg 0.062 / 0.124, SIGReg 0.053 / 0.851, no reg. 0.0000115 / 0.0000583, SVReg 0.324 / 0.871. No-reg. val prediction loss: 0.0000 (as logged).

The values are still far above float32 rounding, which is why rescaling recovers them. A stronger shrink could destroy the information.

## 8. A good probe score does not mean no collapse.

*Part 3 of 5 · Takeaway*

About 5 seconds.

SAY: “So: a good probe score does not mean no collapse. We report collapse metrics next to every score.”

This echoes the course’s own note on the submission page: the scores measure how much information about alpha and zeta the representations hold, not whether they collapsed.

## 9. Hypothesis: SIGReg’s test sees too few samples

*Part 4 of 5 · Our idea*

About 15 seconds. Part 4 (Our idea, 60 s) = this slide 15 + our criterion 45.

SAY: “Why does SIGReg collapse here? Our hypothesis: in the baseline code, each sample’s whole feature map is flattened into one 25,088-number vector, and the test runs on micro-batches of eight. Eight points span at most eight directions, so a batch can’t reveal whether the embedding uses one direction or a hundred. We will test this by applying SIGReg to token rows instead.”

BE CAREFUL: this is a hypothesis, not a result. We have not run the fix yet.

BACKGROUND: SIGReg (LeJEPA, Balestriero & LeCun 2025) projects the batch on random directions and checks each 1-D projection against a standard Gaussian (Epps–Pulley test). Das & Chaudhari, “LeJEPA Features Are Not Isotropic, and Should Not Be” (arXiv:2611.31216) report that SIGReg accepts batches spanning far fewer dimensions than it should, and gets weaker at small batch size. Check their numbers before quoting them in the report.

Why VICReg is not affected: it treats every one of the 196 positions as a sample, so it sees 1,568 rows of 128 numbers per micro-batch.

## 10. [Name]: [the idea in one line]

*Part 4 of 5 · Our idea*

About 45 seconds. PLACEHOLDER: fill in with the criterion v0 result (expected tonight, Dec 11) before recording.

TEMPLATE: “Our criterion, [name], does [idea in one sentence]. It targets [which failure: SIGReg’s few samples / the pooled vector’s rank or scale]. On validation it reaches linear [x] and kNN [y], with a pooled RankMe of [z], compared with VICReg’s 0.31 and 0.26.”

IF IT IS NOT READY: say the left column out loud. “From this diagnosis, a good criterion should compute its statistics over many rows, protect the pooled vector the probes read, in both rank and scale, and keep nearest neighbours meaningful. That is what we are building now.” Then delete the right card.

Don’t show a number here that is not in results/ (team rule: every number comes from a logged run).

## 11. Next: three seeds, our criterion, ablations

*Part 5 of 5 · Next steps*

About 10 seconds (all of Part 5).

SAY: “Next: three seeds per method, our criterion under the same conditions, and ablations on where the regularizer acts and how many samples it sees. Thank you.”

TIMING CHECK, the five parts of docs/figures_report_task.md (220 s, 20 s spare):
1. Problem 40 s: cover 5, JEPA 35.
2. Setup 40 s.
3. Baseline diagnosis 70 s: what we compare 20, probe results 20, rank 15, scale 10, takeaway 5.
4. Our idea 60 s: SIGReg hypothesis 15, our criterion 45.
5. Next steps 10 s.
If you run long, shorten setup first; keep the diagnosis.

Everything after this slide is the appendix: not part of the 4 minutes.

## 12. Background for the speaker and for questions

*Appendix*

Not part of the 4-minute video. These slides explain every method and figure from scratch, so you can answer questions and write the report. Each slide’s notes add detail.

## 13. JEPA in plain words

*Appendix · Basics*

JEPA = Joint-Embedding Predictive Architecture (LeCun’s proposal; I-JEPA and V-JEPA are image and video versions). “Joint embedding”: context and target go through the same encoder. “Predictive”: a predictor maps one embedding to the other.

The training loop, one step:
1. Take a window of 8 consecutive frames; the first 4 are the context x, the last 4 the target y.
2. z_x = f(x), z_y = f(y): two 128 × 14 × 14 maps.
3. ẑ_y = g(z_x): the predicted target map.
4. Loss = 2 · MSE(ẑ_y, z_y) + λ · R(Z). Gradients flow into both f and g (no stop-gradient, no EMA target in this baseline).

Why that alone collapses: f(anything) = constant makes ẑ_y = z_y trivially. R(Z) is what stops this.

Why it should learn physics: to predict how the fields evolve, the encoder must capture what governs the evolution, and α and ζ do. That is the bet the probes test.

Training details you might be asked about: input noise (std 1.0) is added to the frames during training; channels are standardized with train-split statistics; cosine learning-rate schedule with 2 warm-up epochs.

## 14. Three ways an embedding can collapse

*Appendix · Basics*

Each sketch shows embeddings of many inputs as dots in 2-D (the real ones are 128-D).

Complete collapse: the textbook failure, and what the JEPA loss alone rewards. We did not see it in pure form, but the no-regularizer run is close: it kept its shape while its median std shrank about 5,000 times relative to VICReg (that is scale collapse), and its prediction loss hit 0.

Dimensional collapse (Jing et al. 2021, “Understanding Dimensional Collapse in Contrastive Self-supervised Learning”, arXiv:2110.09348): the embedding varies only along a few directions. Information that needed the other directions is gone. Measured by RankMe and by the singular-value spectrum. Our SIGReg run (RankMe 1.9 pooled) and SVReg run (8.2) are examples.

Scale collapse: all coordinates shrink together. The arrangement of the points survives, so after z-scoring each dimension (score.py does this) a probe can still read it, as long as float precision holds. Measured by per-dimension std.

Why rank and scale need different metrics: RankMe divides by the total, so it ignores scale; std ignores how directions are shared. We report both.

## 15. The data: active_matter from The Well

*Appendix · Setup*

Source for the counts: ENV.md (checked on the local copy) and score.py’s docstring (12,950 / 1,776 / 1,924 windows with 4 frames). 81 − 8 + 1 = 74 windows per trajectory; 175 × 74 = 12,950.

The course brief quotes 8,750 / 1,200 / 1,300 samples; that is a different way of counting samples. The numbers above are the ones score.py checks.

What α and ζ mean physically (from the brief): α is the active dipole strength (how hard the particles push the fluid), ζ the steric alignment (how strongly neighbouring rods line up). Both are constant within a trajectory and shape how the fields evolve, which is why a predictive model should pick them up.

Rule: the labels are only used by the frozen-encoder probes, never to train the encoder. Training uses only the train split; val is for choosing; test only for the final score.py --test run.

Preprocessing: the raw 256 × 256 frames are resized to 224 × 224 (bilinear; configs/dataset/active_matter.yaml, resolution: 224); each channel is standardized with train-split statistics.

## 16. VICReg: a floor on each channel’s spread, plus decorrelation

*Appendix · Criteria*

Paper: Bardes, Ponce, LeCun, “VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning”, 2021, arXiv:2105.04906. Code: physics_jepa/model.py, vicreg_loss_3d and vicreg_loss.

In words:
• Variance term v: for each of the 128 channels, measure its standard deviation over the rows. Below 1 costs (1 − σ); at 1 or above costs nothing (a hinge). This stops any channel from going flat.
• Covariance term c: penalize correlation between channels, so two channels don’t carry the same thing. This pushes toward many independent directions.
• Z = the rows (tokens) in one chunk; ẑ = the predictor’s output, z = the encoder’s target embedding. Both get the terms.

Weights in our config: prediction 2, variance 40, covariance 2 (configs/vicreg.yaml).

The VICReg paper calls the prediction term “invariance”: there it compares two augmented views of one image; here it compares prediction and target.

The course brief’s simplest R(Z) (its equation 2) is exactly the variance term.

## 17. SIGReg: make every 1-D projection look Gaussian

*Appendix · Criteria*

Paper: Balestriero & LeCun, “LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics”, 2025, arXiv:2511.08544. SIGReg = Sketched Isotropic Gaussian Regularization. Code: physics_jepa/model.py, class BCS and vicreg_loss_bcs (the baseline calls it “gaussian_matching”).

The idea: LeJEPA argues that an isotropic Gaussian is the best distribution for embeddings that will be read by linear probes. Testing “is this 25,088-d cloud Gaussian?” directly is hopeless, so SIGReg tests many 1-D projections instead (a “sketch”).

The Epps–Pulley statistic: φ_u is the empirical characteristic function of the projected values (the average of e^(i t s) over the batch). For a standard normal it equals e^(−t²/2). EP measures the weighted squared gap between the two, evaluated at 17 points t in [−4, 4] and integrated with the trapezoid rule.

What we changed in the baseline (flag bcs_resample: true): the baseline reseeded its random directions to the same value at every call, so it always tested the same 1,024 directions. LeJEPA draws new ones each step; so do we now.

Our result: pooled RankMe 1.92, tokens 4.12; one axis holds 99.9% of the pooled variance. Yet its linear MSE (0.243) is the best of all methods. Our hypothesis for the collapse is on the main slide “Why SIGReg collapses here”.

## 18. SVReg: a floor on the spread along random directions

*Appendix · Criteria*

Paper: Ren, Wang, Hoang, Kuang, LeCun, “The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps”, arXiv:2611.35007, Eq. 1. Code: physics_jepa/criteria.py, svreg_loss and svreg_loss_3d. Spec: docs/svreg_spec.md.

In words: pick a random direction in the 128-d space, project the rows on it, and measure the spread. Below 1 costs (1 − std)²; at 1 or above costs nothing. Average over 256 directions.

Why random directions help (the “diagonal collapse” example in tests/test_criteria.py): in 2-D, let z1 = z2, each with std 1. Each axis has std 1, so VICReg’s variance term is 0. But along the direction (1, −1)/√2 the spread is 0, so SVReg is positive. (VICReg’s covariance term would catch this case in its own way.)

What it does not do: no covariance term and no Gaussian target. It only sets a floor.

Weight: we used 40, the same as VICReg’s variance weight, for a fair first comparison. The paper tunes λ between 1 and 100 per task, and its squared hinge pulls more weakly than VICReg’s linear one, so 40 may be too weak. The HPC plan includes a run at 100 (docs/hpc_task.md).

Our result (seed 0): pooled RankMe 8.20, tokens 16.45; linear 0.255, kNN 0.538. Its kNN is worse than the random encoder’s (0.374).

## 19. How score.py grades an encoder

*Appendix · Evaluation*

score.py is the course’s official scorer; we may not change it. Our export script is scripts/export_npz.py.

The .npz format (from score.py’s docstring): X_train, X_val, X_test (N × d embeddings, d ≤ 1024); y_* (raw α, ζ); ids_* (“file:object:t0” strings, one per window, matching the dataset); num_frames. score.py checks every id and label against the dataset files, so it needs the data folder to run.

Linear probe = sklearn Ridge (one linear layer with weight decay). kNN = KNeighborsRegressor: predict the average label of the k nearest training windows. Hyperparameters are picked on val, so val numbers are slightly optimistic; the leaderboard uses test.

The receipt: running “python score.py --test team.npz” prints the test MSE and one line starting with “receipt”: the file’s SHA-256 fingerprint, score.py’s fingerprint, frames, d, linear and kNN test MSE. That line goes into the Brightspace submission. Rule: only a human runs --test, once, on the file we chose on val.

The course’s note on the submission page says exactly this slide’s point: the scores measure how much information about α and ζ the representation holds, not whether it collapsed.

## 20. What we measure on the embeddings

*Appendix · Collapse metrics*

All of these come from analysis/collapse.py (the team’s shared toolkit, with unit tests on known cases: an isotropic Gaussian gives RankMe close to d, a rank-k matrix gives RankMe ≤ k, a constant matrix gives 1).

Per-dimension std: population std (ddof = 0) of each column of Z. A dimension counts as dead when its std is ≤ 0.001 × the largest std. That count is scale-free, so we also report the absolute max and median std to catch a uniform shrink.

Singular spectrum: singular values of Z after subtracting each column’s mean. σ_k² is proportional to the variance along the k-th principal direction. The plots divide by σ1 to compare shapes.

RankMe: Garrido, Balestriero, Najman, LeCun, “RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank”, 2022, arXiv:2210.02885. It is the exponential of the entropy of the normalized singular values, the same as Roy & Vetterli’s effective rank (2007). Example: 4 equal singular values and 124 zeros give RankMe = 4.

Share of variance in the top 1 or top 10 directions: also in results//seed0/collapse.json (var_top1, var_top10). SIGReg: 99.9% in the top direction.

## 21. Reading the spectrum figure

*Appendix · Figures*

This figure is the picture behind RankMe: RankMe summarizes this curve in one number.

Exact values from results//seed0/spectrum_pooled.csv: σ2/σ1 is 0.72 for VICReg, 0.61 for no regularizer, 0.65 for SVReg, 0.73 for random init, but only 0.025 for SIGReg: its second direction is already 40 times smaller than the first. First k where σk/σ1 < 1%: SIGReg 4, SVReg 13, random init 82, no regularizer 120, VICReg never (its smallest is about 1.1%).

Why VICReg is flattest: its covariance term pushes channels to be uncorrelated, which spreads variance over many directions (on the tokens; the pooled vector inherits some of it).

Regenerate with: python scripts/make_figures.py (reads results/, writes report/figures/).

## 22. Reading the PCA figure (colored by α)

*Appendix · Figures*

PCA = principal component analysis. PC1 is the direction along which the pooled embeddings vary most; PC2 the next, at right angles to PC1. The percentages in the axis labels are each axis’s share of the total variance (VICReg: 32% and 16%; SIGReg: 99.9% and 0.06%).

Why equal axes: with separate scales, matplotlib would stretch SIGReg’s PC2 about 40 times and the panel would look like a healthy 2-D cloud. Equal axes show its collapse honestly.

Limits of this picture: it shows 2 of 128 directions. A linear probe uses all of them, and after score.py rescales every dimension, even low-variance directions count. So a mixed-looking panel can still score well (SIGReg’s linear MSE is the best).

The panels have no tick marks on purpose: the scales differ by orders of magnitude (no regularizer’s embeddings are ~5,000 times smaller), and the std figure shows scale.

Colors: viridis (perceptually uniform and readable with color-vision deficiencies), from green (α = −5) to dark purple (α = −1). Its yellow end is cut off because it nearly vanishes on white.

The loops: see the slide “The same PCA, colored by time”. They are trajectories moving through time, not α.

## 23. The same PCA, colored by ζ

*Appendix · Figures*

Same points and same axes as the α version; only the colors change.

How to talk about this figure if asked: these panels are a sanity check, not evidence on their own. The numbers that matter are the probe MSE and the collapse metrics.

On SIGReg: the pooled embedding has 99.9% of its variance on one axis. A linear probe after score.py’s per-dimension rescaling can still use the remaining directions, which is a plausible reason its linear MSE stays good while kNN (which works on distances, dominated by the big axis) suffers. This is an interpretation; we have not tested it yet. A clean test: probe on the top-k principal components only and see how MSE changes with k.

Colors: viridis, as for α. Its change of hue keeps the 9 levels apart, which one blue could not.

## 24. The same PCA, colored by time: the loops are trajectories

*Appendix · Figures*

Not in the 4-minute talk. Use it if asked about the loops in the PCA plots.

What it shows: the shape of the PCA clouds follows time inside each simulation more than it follows α or ζ. The outer arms are the first ~20 frames of trajectories (the simulation’s early, transient phase); later windows sit in the dense core.

Numbers (quick check on results//seed0/pca_val.csv, the t0 is the last field of each window id; not yet a function in analysis/):
• Share of the outermost 10% of points (distance from the median point) with t0 < 20: random init 60%, VICReg 48%, SIGReg 66%, no reg. 65%, SVReg 71%; all points: 27%.
• Spearman correlation between t0 and distance from the center: −0.22 (random init) to −0.35 (SVReg).
• Consecutive windows of one trajectory (t0 → t0 + 1) are 0.16–0.21 times as far apart as two random windows of the same trajectory. Careful: consecutive windows share 3 of their 4 frames, so part of this closeness is by construction.

Why it matters: because it holds for the untrained encoder too, it is a property of the inputs, not something training creates. The top principal directions mix time with the physical parameters, which is one reason the PCA panels look mixed even when the probes do well. If this goes into the report, the statistic should be added to analysis/ first (team rule: shared metrics live there).

Colors: viridis, green = low t0, dark purple = high, continuous colorbar.

## 25. All results (val, seed 0)

*Appendix · Numbers*

Source: results/baselines.md, written by scripts/run_pipeline.py; per-run files in results//seed0/ (probe.json, collapse.json).

Probe hyperparameters picked on val by score.py: VICReg Ridge penalty 0.001 and k = 20 (from probe.json; check the others’ probe.json if asked).

Ranking by the mean of the two probes: VICReg 0.285, SIGReg 0.314, no regularizer 0.340, SVReg 0.397, random init 0.479. This ranking uses one seed only.

Seeds 1 and 2 are planned on NYU HPC (docs/hpc_task.md). When they land, results/baselines.md gains rows and scripts/make_figures.py adds error bars.

## 26. Compute and reproducibility

*Appendix · Compute*

Source: results/baselines.md (GPU hours and peak memory from each run’s metrics.jsonl). The random-init floor needs no training: export with --random-init --seed 0.

Precision: bf16 autocast for the encoder and predictor, the loss and its statistics in fp32. We checked bf16 against fp32 on one epoch (results/smoke_test.md): the losses agreed within 0.01–0.4%, and bf16 cut peak memory from 12.3 GB to 7.3 GB.

Planned on NYU HPC (A100 40 GB): seeds 0, 1, 2 for every method, about 13 jobs of ~3 h, ~40 of the 300 GPU hours per student. Spot instances: jobs resume from last.pt after preemption (#SBATCH --requeue).

Reproducibility: every config in configs/, seed in every log, W&B tracking, code diff against the tag “baseline”, and the frozen code for these runs at tags runs-v1 (VICReg, SIGReg, no regularizer) and runs-v2 (adds SVReg). Commits behind each row are in results/baselines.md.

The probes are a separate stage: export_npz.py only reads a checkpoint, and score.py never updates the encoder.
