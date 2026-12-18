# Final report handoff (for Boyu, Dec 17 night)

Everything Yimiao owns is finished. This file lists what is left before submission. All of it is on Boyu's side: tables, Sections 8 and 9, the appendix, packaging. An agent can execute it top to bottom.

Two rules for whoever executes this:

- Do not change the text of `sections/00_abstract.tex`, `01_intro.tex`, `04_baselines.tex`, `05_method.tex`, `06_experiments.tex`, `07_discussion.tex`. They are final and approved. If a table value disagrees with a number in the text, stop and report it. Do not "fix" either side.
- Every number in the report comes from a file under `results/`. No number is typed from memory. No new experiment, no `score.py --test`.

## 1. Where the final files are

Repository `BoyuFan1/DS-GA_1008_FinalProject`, branch `criterion-v0`. Pull the latest commit first (Yimiao posts the hash in the group chat).

| what | file |
|---|---|
| Tables 1 to 4, source | `results/report_tables.md` |
| Table 5, source | `results/compute_table.md` |
| Test results of the readout analysis (39 scores, 3 seeds) | `results/readout_test.md`, section "Summary" and section "Every score" |
| Baselines over 3 seeds | `results/seeds_summary.md`, section "Baselines, seeds 0-2" |
| Between-window share over 3 seeds | `results/between_share_seeds.md` |
| Figures 1 to 4 of the main text (final) | `results/figures_v4/variance_split.pdf`, `probe_curves.pdf`, `variance_tree_epochs.pdf`, `readout_vs_epoch.pdf`, drawn by `scripts/make_report_figures_v4.py` |
| Where every number in the text comes from | `docs/report_sources.md` |

The four figure PDFs are already uploaded to Overleaf `figures/` under the same file names. If `figures/probe_curves.pdf` or `figures/variance_tree_epochs.pdf` in Overleaf still shows grid lines and thin per-seed lines, it is the old one. Copy the file from `results/figures_v4/` over it.

**Important.** `report/build_assets.py` without a flag redraws Figures 1 and 2 and copies the old Figures 3 and 4 from `results/figures_v3/`. That overwrites the final figures. Either always run it with `--tables-only`, or (better, do this once) change `figures()` so that it copies the four main-text PDFs from `results/figures_v4/` and no longer draws `variance_split` and `probe_curves` itself. In the same edit, drop `pca_alpha`, `pca_zeta`, `pca_time`, `error_map`, `error_vs_time` from the copy list. Those figures were removed from the appendix and the PDFs can be deleted from Overleaf `figures/`.

## 2. Tables

The tables in Overleaf are still the Dec 16 versions. `results/report_tables.md` and `results/compute_table.md` are final. Tables 2 and 4 also need columns that `build_assets.py` does not produce yet. Extend `build_assets.py` to read them from `results/readout_test.md` (the existing `rows(path, "## Summary")` helper works on that file). Do not type the values into the `.tex` files by hand. The values below are only there to check the output.

Table 3 (`03_screen`), `a_epochs` and `a_readouts` do not change.

### Table 1, `tables/01_baselines.tex`

Add one column at the right, "Mean, 3 seeds": the validation mean over three seeds as mean ± sample std. Source: last column of Table 1 in `results/report_tables.md` (`build_assets.py` currently drops it). For Random init use the three initializations, row "Random init (3 initializations)", column `mean`, of Table 4 in the same file.

Expected new column: Random init 0.4732 ± 0.0092, No reg. 0.3601 ± 0.0609, VICReg 0.2652 ± 0.0193, SIGReg 0.3602 ± 0.0865, SVReg 0.3907 ± 0.0132.

Add to the caption: "The last column is the validation mean over three seeds (mean $\pm$ sample standard deviation)." The other columns stay seed 0. Section 4 quotes the three-seed values, so the table has to show them.

### Table 2, `tables/02_main.tex`

Keep the three validation columns. Replace the single test column by:

| column | source |
|---|---|
| Test linear, 3 seeds | `readout_test.md` Summary, readout `mean`, column `linear` |
| Test kNN, 3 seeds | same row, column `kNN` |
| Test mean, 3 seeds | same row, column `mean` |
| Test mean, seed 0 | `readout_test.md` "Every score", seed 0, readout `mean`, column `mean` |

Expected:

| Method | Epoch | Val. linear | Val. kNN | Val. mean | Test linear | Test kNN | Test mean | Test mean, seed 0 |
|---|---|---|---|---|---|---|---|---|
| Ours (pooled VC) | 6 | 0.2490 ± 0.0199 | 0.2748 ± 0.0102 | 0.2619 ± 0.0144 | 0.2760 ± 0.0290 | 0.3219 ± 0.0249 | 0.2990 ± 0.0258 | 0.3130 |
| VICReg | 8 | 0.2881 ± 0.0107 | 0.2424 ± 0.0310 | 0.2652 ± 0.0193 | 0.3080 ± 0.0211 | 0.2895 ± 0.0207 | 0.2988 ± 0.0153 | 0.3070 |

The seed-0 column now has four decimals (0.3130 and 0.3070, not 0.31305 and 0.30695). Group the header as Validation (3 seeds), Test (3 seeds), Test (seed 0). If the table is too wide at `\small`, use `\footnotesize`. If it still does not fit, drop Test linear and Test kNN and keep the two test means.

New caption: "Fixed-epoch comparison. Validation and test MSE are the mean $\pm$ sample standard deviation over 3 seeds. The seed-0 test column is the evaluation of the Dec 12 submission. The three-seed test columns come from the evaluation of \secref{readouts}, which was fixed in advance and run once after the submission. Bold marks the lower error in each column."

### Table 4, `tables/04_readouts.tex`

Add a Test block of three columns (`mean`, `mean + std`, `std`, same order as the Validation block) between Validation and Train OOF. Source: `readout_test.md` Summary, column `mean`, one row per readout. Same `estimate()` formatting and the same bold rule as the other columns.

Expected Test block:

| Features | mean | mean + std | std |
|---|---|---|---|
| Input statistics (no encoder) | 0.6426 | 0.1749 | 0.1534 |
| Random init | 0.4893 ± 0.0168 | 0.1597 ± 0.0119 | 0.1440 ± 0.0047 |
| No reg. | 0.3034 | 0.2607 | 0.3136 |
| VICReg | 0.2988 ± 0.0153 | 0.2528 ± 0.0032 | 0.3225 ± 0.0079 |
| SIGReg | 0.3454 | 0.1966 | 0.1933 |
| SVReg | 0.4009 | 0.2815 | 0.3278 |
| Ours (pooled VC) | 0.2990 ± 0.0258 | 0.1737 ± 0.0015 | 0.1699 ± 0.0060 |

Ten columns are wide. Use `\footnotesize` first. If there is still an overfull box, print this one table with three decimals (the text quotes three decimals).

Add to the caption: "Test entries come from an evaluation fixed in advance and run once after the submission, with the same seeds as the validation entries."

### Table 5, `tables/05_compute.tex`, and Section 8

Regenerate from `results/compute_table.md`. The table then has 15 training runs (five methods, seeds 0 to 2, all 15 epochs, no "partial" row), "Other screening runs" 8.82, "Training incl. screening" 49.65, "Validation sweeps" 10.12.

In `sections/08_compute.tex` replace the two sentences with the old totals by:

```latex
\tabref{compute} accounts for 49.65 GPU-hours of training and 10.12 hours of validation sweeps.
These totals exclude standalone exports, scoring and CPU analysis.
```

The clause "and cover only part of the second SIGReg run" must go. Every run is complete now. `build_assets.py` prints a warning as long as the prose and the table disagree.

## 3. Section 9, Statement of Contributions

File `sections/09_contributions.tex`. Yimiao's block, Liangyu's block and the paragraph on Claude are final. Left to do:

1. Replace the `\slot{Boyu Fan: ...}` line by a numbered list in the same format as Yimiao's:

```latex
\paragraph{Boyu Fan.}
\begin{enumerate}\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}
\item ...
\end{enumerate}
```

   One item per piece of work, verb first, each pointing to a section, table, figure or file, and only what Boyu did himself. Candidates to edit until they are true: the ICML report project and `build_assets.py`, which generates Tables 1 to 5 and the appendix tables from the result files; Sections 2, 3 and 8, the broader impact paragraph and the appendix; the slides of the Dec 12 video and Boyu's part of the presentation; the Dec 12 submission package; the final report package and its submission. If a line mentions figures, name them. Figures 1 to 4 of the main text come from `scripts/make_report_figures_v4.py`, so they do not belong in this list.
2. In "Use of language models", the first sentence says "We used OpenAI Codex ...". Change it to "Boyu used OpenAI Codex ..." (Yimiao used only Claude), keep it accurate about what Codex did, and add one clause on what Boyu checked himself.
3. Delete every `%` comment line in this file.
4. Tell Yimiao when the section is done. He posts the final text in the group chat before anyone submits.

## 4. Other fixes before compiling

- `refs.bib`, entry `ohana2026` (The Well): change `year={2026}` to `year={2024}`. The paper is NeurIPS 2024, Datasets and Benchmarks. Keep the key, the sections cite it.
- `main.tex`: set `\draftfalse` once the slot in Section 9 is gone. This hides the slots, moves Table 1 back into Section 4 and changes two `\clearpage`.
- `sections/appendix.tex`, "Changes from the baseline" and "Code versions": both still name the snapshot `248a2b9`. The three-seed baselines, the test evaluation and the final figures came later. Replace it by the final commit of `criterion-v0`, and recompute the diff size with the command in the comment above that sentence. Add that the baseline seeds 1 and 2 also use the `runs-v4` training code.
- `README.md` in the report folder: the section "Data checks before submission" is out of date (seed-0 only Table 1, no test results for the readouts, partial SIGReg run). Delete or rewrite it. The line "Liangyu reviews Sections 2, 3 and 8 ..." contradicts Section 9. Remove it.
- Header comments such as `% Liangyu | docs/report_outline.md ...` at the top of `02`, `03`, `08`: remove these planning comments if the LaTeX source is part of the submission.
- The report links to the repository without a branch. The final state lives on `criterion-v0`, not on `main`. Before submitting, either merge `criterion-v0` into `main` or name the branch and the final commit in the appendix, and make sure the graders can open the repository.

## 5. Final check

1. `python report/build_assets.py --tables-only`, then compile with pdfLaTeX and BibTeX.
2. No `??` in the PDF, no gray slot text, no overfull table.
3. Table 1 sits in Section 4. Figures 1 to 4 have no grid lines.
4. Cross-check against the text: Section 6.1 quotes 0.262 ± 0.014 and 0.265 ± 0.019 (validation), 0.313 and 0.307 (test, seed 0), 0.299 and 0.299 (test, 3 seeds). Section 6.4 quotes 0.125, 0.141, 0.156 (validation, `std`) and 0.170, 0.323, 0.153, 0.144 (test, `std`). Section 8 quotes 49.65 and 10.12. All of them must be readable off the tables after rounding.
5. Page count of the main text is between 6 and 8.
6. Send the compiled PDF to Yimiao before submitting.
