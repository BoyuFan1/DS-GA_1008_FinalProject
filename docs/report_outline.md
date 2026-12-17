# Report outline (shared by all three writers)

Version 2.2 (Dec 17, 10 AM ET; 2.2 = Findings 1-2 of §4 and two §7 bullets corrected for the three-seed baselines, `results/seeds_summary.md` at 2f5b481). Version 2.1 (Dec 16, 3:30 PM ET). Version 2 was rebuilt around the Dec 16 analysis results; 2.1 fixes act 3 and §6.4 with the replication and controls (`results/readout_ablation.md`, section A3b, commit 4eb1d32). What changed since version 1: the story now has three acts (the readout finding is the third), 6.4 and 6.5 are rewritten, the page target is lower, and Fermat's deadlines moved earlier.

Final report for the DL Fall 2026 project. Due **Mon Dec 21, 11:59 PM ET** (we submit by 6 PM). ICML 2026 template, **6-8 pages** (`project.pdf` section 8, checked Dec 15). The spec does not say whether references or an appendix count, so we follow the ICML convention (references after the main text). **Target: 6 to 6.5 pages of main text, no padding.** The budget below adds up to 6.5.

Read `AGENTS.md` first. Three rules matter most here:
- **Every number in the report comes from a file in `results/`.** Numbers in this outline are from working notes and are marked `[check]`; copy the final value from the named file, never from this outline.
- **Real references only.** Every BibTeX entry is copied from the paper's own arXiv / publisher page.
- **The course's LLM rule** (`project.pdf` section 6): "You may use LLMs, as you would any other tool, but the ideas and the analysis must be your own, and you are responsible for every claim and reference in the report. Reports that read like AI slop, with unsupported claims or invented references, will be penalized." So: whoever owns a section rewrites any AI-drafted text in their own words, can defend every sentence, and deletes anything that is not backed by a file in `results/` or a paper they opened.

## Naming (use exactly these in text, tables, figures)
Methods: `Ours (pooled VC)`, `VICReg`, `SIGReg`, `SVReg`, `No reg.`, `Random init`. Never use internal names (S1-S7, pooledvc, queue variant names) outside the ablation table, where each row gets a descriptive label.

Readouts (how the 128 x 14 x 14 encoder output becomes the probe input): `mean` (global average over the 196 positions, 128-d, the default everywhere), `std` (per-channel standard deviation over the 196 positions, 128-d), `mean + std` (the two concatenated, 256-d). Do not write "mean ± std" for a readout: that notation is reserved for statistics over seeds. The result files use the script's names: `gap` = `mean`, `mean+std` = `mean + std`, `std only` = `std`. `Input statistics` = no encoder: the spatial mean and std of each of the 11 input channels in each of the 4 frames (44 values each), after our input normalization.

## The story in three acts
1. **Diagnosis.** The baseline VICReg term constrains per-position vectors, but the probes read the per-window average. Under VICReg, 99.5% of the variance is within a window `[check]`.
2. **Remedy.** Pooled VC applies the same variance + covariance constraint to the pooled vectors. Result: on par with VICReg on the mean score; over three seeds it is consistently better on the linear probe and worse on kNN; late in training its added variance moves to the time direction inside a trajectory, which carries no label information (a prediction we wrote down before running the variance tree, and it held in all three seeds).
3. **The twist.** The within-window variation that act 1 treated as waste is where the labels are. The spatial std of the input fields alone, with no encoder (44 numbers per window), gives a val mean error of 0.125, lower than any encoder with any readout we tested. A randomly initialized encoder passes this signal through (`std` readout 0.141 ± 0.004 over three initializations, against 0.473 ± 0.009 with the `mean` readout). The `mean` readout averages it away. Training with VICReg removes it from the features (`std` readout: 0.129 after 2 epochs, 0.329 after 15, seed 0; 0.284 ± 0.003 at epoch 8 over three seeds), while pooled VC keeps most of it at its best epoch (0.156 ± 0.009). All numbers: `results/readout_ablation.md`, A3b; copy from there.

One-sentence version for the abstract: we diagnose a mismatch between where VICReg puts its variance and what the probes read, fix it with a pooled criterion that ends up on par with VICReg, and then show that the label signal sits in the spatial amplitude of the input fields, which the mean readout discards and VICReg training erases.

## Honest claims (do not strengthen these)
- Ours vs VICReg is **on par**. Val mean over 3 seeds is 0.262 vs 0.265 `[check seeds_summary.md]`; seed-0 test favours VICReg slightly. The probe split (Ours better linear, VICReg better kNN) has the same sign in all three seeds: write "consistent across the three seeds", never "significant".
- Our test score is low in absolute terms, and so is our own VICReg baseline (seed-0 test mean about 0.31 for both `[check test_table.md]`). The study holds the baseline pipeline fixed (small encoder, 15 epochs, 128-d mean readout) and varies only the regularizer.
- The variance tree is correlational. It is consistent with our explanation of the late kNN degradation; it does not prove it. No reg. has the highest between-combination share and not the best probes: say so.
- The readout result is a **val-only analysis**. We did not run the test set on any new readout, and the submitted embedding is unchanged (mean readout).
- Do NOT write "a random encoder beats trained encoders" as the finding. The control shows the signal is already in the input statistics (0.125 with no encoder); the random encoder only passes it through. The finding is about where the label information is and what the readout and the regularizer do to it.
- Under the `std` or `mean + std` readout **no trained encoder beats the input statistics**, ours included. That is a negative result for every regularizer in this protocol. State it plainly.
- Why VICReg removes the std signal is a **hypothesis**: its per-position variance hinge pushes every channel's std to 1 (per-position std is 1.00-1.04 in every dimension at epoch 8, `results/vicreg-ep8/seed0/collapse.json`), which would equalize amplitude across windows. Supporting but correlational: the combination share of the `std` features is 0.156 for VICReg against 0.379 for Random init, 0.348 for Ours, 0.538 for the input statistics (A3b, part 6). We did not test it with an intervention.
- The epoch series of the readouts is seed 0 only; the three-seed numbers exist at the frozen epochs (Ours 6, VICReg 8) and for three random initializations. Other methods' readouts are seed 0.
- Pooled VC also loses part of the signal late in training (`std` readout 0.150 at epoch 6, 0.200 at epoch 15, seed 0).

## Sections

| § | Section | Pages | Owner | Deadline (ET) |
|---|---|---|---|---|
| 0 | Abstract | 0.15 | Fermat | Fri Dec 18 |
| 1 | Introduction | 0.5 | Fermat | Fri Dec 18 |
| 2 | Related work | 0.4 | Liangyu | Thu Dec 17, 11:59 PM |
| 3 | Setup | 0.6 | Liangyu | Thu Dec 17, 11:59 PM |
| 4 | Baselines and the diagnosis (act 1) | 1.0 | Fermat | Fri Dec 18 |
| 5 | Method | 0.6 | Fermat | Fri Dec 18 |
| 6 | Experiments (acts 2 and 3) | 2.2 | Fermat | Fri Dec 18 |
| 7 | Discussion and limitations | 0.5 | Fermat (+ ethics paragraph: Liangyu) | Fri Dec 18 |
| 8 | Compute and reproducibility | 0.3 | Liangyu (table generated by script) | Thu Dec 17, 11:59 PM |
| 9 | Statement of Contributions, LLM usage | 0.25 | everyone, 2-3 lines each; Boyu assembles | Sun Dec 20 |
| A | Appendix | not counted | Boyu | Sat Dec 19 |

A base draft of Fermat's sections is ready Thu Dec 17 evening; Fermat rewrites it Fri Dec 18. If Liangyu's sections are not in by the Thursday deadline, a backup draft of §2, §3, §8 goes in instead and Boyu assembles from that.

If the draft runs long: move Table 3 details and the §8 table to the appendix first, then the error map.

### 1. Introduction
- JEPAs need an anti-collapse term; which statistic it constrains, and on which tensor, is a design choice.
- Observation: the baseline regularizes per-position vectors of g(f(x)) and f(y); the downstream probes read the pooled f(x).
- Contributions: (1) a variance decomposition showing where each regularizer puts its variance, at three levels (position, window, trajectory / parameter combination); (2) pooled VC, a variance + covariance term on pooled encoder outputs, evaluated with ablations and three seeds, including its failure case; (3) a readout analysis showing that the label information sits in within-window spatial statistics, which reframes the diagnosis.

### 2. Related work (Liangyu)
Position our work against, in about 300 words: VICReg and Barlow Twins (variance / covariance regularization); LeJEPA / SIGReg (match an isotropic Gaussian); SVReg (sliced variance, arXiv 2611.35007); RankMe and dimensional collapse (Jing et al. 2021) as collapse metrics; the baseline, Qu et al., arXiv 2603.13227; the weakness of batch-statistics regularizers at small batch size (PolarReg, arXiv 2611.31216). One sentence on second-order pooling / feature statistics as readouts, only if a paper we actually opened supports it. Starting notes: `docs/related_work.md`. Cite a paper only if the text uses it.

### 3. Setup (Liangyu)
Facts to verify against the repo (`configs/`, `ENV.md`, `results/smoke_test.md`, `results/baselines.md`, `score.py`) before writing:
- Data: active_matter from The Well; 225 trajectories = 45 (alpha, zeta) combinations x 5; split 175 / 24 / 26 trajectories; 11 channels, resized 256 -> 224; a sample is 4 context frames and the next 4 target frames; 12,950 / 1,776 / 1,924 windows. The val split covers 16 of the 45 combinations `[check error_anatomy.md]`.
- Model: convolutional encoder f (about 2.1M parameters, output 128 x 14 x 14) and convolutional predictor g (about 0.8M). `[check]`
- Training: 15 epochs for every method (the course config says 30; same budget for all), micro-batch 8 with gradient accumulation to 256, bf16 mixed precision, per-channel input normalization, cosine schedule. Regularizers see 8 windows at a time. `[check]`
- Baseline regularizer: VICReg on the 8 x 196 = 1568 per-position rows, on both branches, default coefficients. `[check]`
- Evaluation: frozen encoder, mean readout to 128-d, `score.py`: per-dimension standardization, Ridge and kNN regression of z-scored alpha and zeta, hyperparameters chosen on val, MSE; "mean" in tables = average of the linear and kNN MSE. Random-init encoder as the floor (val linear 0.584, kNN 0.374 `[check]`).
- Model selection: epochs and variants chosen on val; test was run once per method for seed 0 after all selections were frozen.
- Changes to the baseline code (one sentence here, list in the appendix): SIGReg direction resampling bug, config issue that silently ran VICReg instead of SIGReg, warmup, gradient accumulation, resume, seeds.

### 4. Baselines and the diagnosis (act 1)
- Table 1: Random init, No reg., VICReg, SIGReg, SVReg at their val-best epochs: linear and kNN MSE for alpha and zeta, RankMe (pooled / per-position), between-window variance share; mean ± std over seeds 0-2 once A6 is in. Source: `results/report_tables.md`.
- Finding 1 (three seeds): on the linear probe SIGReg and SVReg are level with VICReg (0.289, 0.275 vs 0.288); on kNN they are about twice as bad (0.431, 0.507 vs 0.242). Pooled RankMe is about 2 and 8-9 of 128 in every seed (dimensional collapse at the pooled level). Do NOT write "SIGReg / SVReg have the best linear scores": that was seed 0 only.
- Finding 2: No reg. collapses in scale (pooled per-dimension std around 1e-4 at its best epoch 8: median 1.4e-4, `results/noreg-ep8/seed0/collapse.json`) but the probe's standardization keeps it from failing outright (val mean 0.360 ± 0.061 over three seeds vs 0.473 for Random init), and RankMe cannot see it. It is NOT free: 0.09 worse than VICReg and unstable over seeds (0.291 / 0.406 / 0.383; seed 0 was its best). A metric failure worth one paragraph.
- Finding 3 (the motivation): under VICReg, 99.5% of the per-position variance is within a window `[check]`. Fig 1: `results/figures_v2/variance_split.png`.
- One sentence: on the linear probe zeta error is 2.4-4.3x alpha error for every trained method (Table 1; not true for kNN: SVReg 0.96x, No reg. 1.4x); the error map is in the appendix.

### 5. Method
- Definition: pooled vectors of context and target encoder outputs, P: 16 x 128 per micro-batch; VICReg-style variance hinge and covariance penalty on P; added to the unchanged baseline loss with coefficient 45 (set by gradient-norm calibration). Formula: `docs/slides_task.md`.
- Design choices, each backed by an ablation row in 6.2: encoder outputs rather than predictor outputs (that is what the probe reads); add rather than replace; covariance is required; no queue. Caveat to state in the text: the replace, variance-only, correlation, covariance x25 and smaller-coefficient rows were all run on the queue variant, so they are ablations around that variant; only "queue vs no queue" compares against the final method directly.

### 6. Experiments
Act 2:
- 6.1 Main result. Table 2: Ours vs VICReg, val linear / kNN / mean, mean ± std over seeds 0-2, at the frozen epochs (Ours 6, VICReg 8); test numbers for seed 0 only. Text: on par on the mean; opposite probes with the same sign in every seed. Sources: `results/seeds_summary.md`, `results/test_table.md`.
- 6.2 Ablations (6 epochs, seed 0). Table 3 from `results/report_tables.md` (built from `results/criterion_screen.md`): replace token VICReg, variance only, with queue, correlation instead of covariance, covariance x25, smaller coefficient; one column says queue on / off for every row. Two opposite failures of the same term: with a queue the pooled rank collapses; without it, late training keeps adding directions.
- 6.3 Training dynamics and where the added variance goes. Fig 2: linear and kNN val MSE per epoch, Ours vs VICReg, seed band: Ours is better on linear from epoch 4 on in all three seeds (the one exception overall is seed 0, epoch 2), its kNN degrades after epoch 6. Fig 3: the variance tree (pooled variance split into between-combination, between-trajectory within a combination, between-window within a trajectory), combination share per epoch for Ours and VICReg, three seeds. State the prediction as it was written before the run (Ours' combination share falls from epoch 6 to 15, VICReg's does not) and that it held in all three seeds `[check variance_tree.md]`. Source: `results/variance_tree.md`.

Act 3:
- 6.4 What the mean readout throws away. Table 4 (in `results/report_tables.md` it is headed "Table 5: readouts"): val mean for `mean`, `std`, `mean + std` on Input statistics (no encoder), Random init (3 initializations), VICReg and Ours (3 seeds), No reg. / SIGReg / SVReg (seed 0); last column train out-of-fold. Fig 4: `results/figures_v3/readout_vs_epoch.pdf` (seed 0, random-init levels as gray lines). Four statements, in this order:
  (a) The control first: the `std` of the input fields with no encoder scores 0.125 (linear alpha error 0.0135), lower than every encoder and readout in the table. The labels are largely written in the spatial amplitude of the fields.
  (b) The `mean` readout discards it: Random init goes from 0.473 ± 0.009 (`mean`) to 0.141 ± 0.004 (`std`); Ours from 0.262 ± 0.014 to 0.156 ± 0.009.
  (c) VICReg training removes it from the features: `std` readout 0.129 at epoch 2, 0.329 at epoch 15 (seed 0), 0.284 ± 0.003 at epoch 8 (three seeds); for VICReg only `mean + std` helps (0.206 ± 0.004). Pooled VC keeps it at epoch 6 and loses part of it later. Explanation = hypothesis (see Honest claims).
  (d) The check on train: out-of-fold over all 45 combinations, `mean` -> `mean + std`: Random init 0.567 -> 0.204, Ours 0.341 -> 0.222, VICReg 0.340 -> 0.275, Input statistics 0.794 -> 0.217. Same picture, so it is not an artifact of the 16 val combinations.
  Close with the negative result: with the better readout no trained encoder beats the input statistics. Sources: `results/readout_ablation.md` (A3b parts 1-6). No test number for any new readout.

### 7. Discussion and limitations
- What the three acts add up to: the diagnosis in act 1 was right about where the variance is and wrong about what it means. Regularizing the pooled vector addresses a real mismatch but not the one that limits the score: in this protocol the score is limited by a readout that averages away amplitude, and the task rewards keeping simple input statistics more than learning dynamics. This is also why our absolute error (and our own VICReg baseline's) is high.
- Val -> test ranking reversal and selection bias (our variant was chosen among 7 variants x epochs on 24 val trajectories; val covers fewer edge-of-grid combinations than train `[check]`).
- Between-window share alone does not decide the score (No reg. has about the same share as VICReg and scores 0.09 worse on val over three seeds). Do not lean on "No reg. has the best seed-0 test mean": seed 0 is No reg.'s best seed on val, and test has one seed per method, so we do not rank methods on test.
- How much each choice matters (val, three seeds): collapsed vs not, about 0.10 (0.36-0.39 vs 0.26); Ours vs VICReg, 0.003; `mean` -> `std` readout, about 0.10.
- Limitations: one dataset, 15 epochs, statistics on 8 windows, SVReg coefficient not tuned, readout analysis on val only, variance tree is correlational.
- Future work: a regularizer on within-window statistics (the std vector) across windows, or a variance constraint that does not normalize per-window amplitude; decaying the pooled term after warm-up; direct control of the spectrum.
- Ethics / broader impact: one short paragraph (Liangyu).

### 8. Compute and reproducibility (Liangyu)
Table 5 from `results/compute_table.md`: per run, GPU, wall-clock hours, peak memory, precision; totals including screening runs, restarts and evaluation. All runs on one local RTX 4090. Then 3-4 sentences: repo, tags, how to reproduce a table (README section written by Boyu).

### 9. Statement of Contributions, LLM usage
Each member writes their own 2-3 lines, truthfully; every line names work that can be pointed to in the repo or the report. LLM usage: which tools, for what (discussing and stress-testing ideas, specs, code, running and monitoring experiments, reviewing results, drafting text), and what humans decided and checked.

### Appendix
Error map per (alpha, zeta) cell and error vs window position (`results/error_anatomy.md`); baseline fix list with commit ids; per-epoch tables; full readout table including the 2x2-pooled variants and the per-probe, per-target numbers; singular value spectrum, per-dimension std, PCA figures (`results/figures_v2/`); hyperparameters; exact commands.
