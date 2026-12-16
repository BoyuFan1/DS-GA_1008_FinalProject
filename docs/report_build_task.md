# Report build, packaging and submission task (owner: Boyu)

Goal: you own the report as a document (skeleton, figures, tables, page fit) and the final package and upload. Text comes from Liangyu (§2, §3, §8) and Fermat (abstract, §1, §4-§7). Read `AGENTS.md` and `docs/report_outline.md` first.

All results live on branch `criterion-v0` (`git fetch origin && git switch criterion-v0`). Never run `score.py --test`. Nothing here needs training.

## 1. Skeleton - by Wed Dec 16, 11:59 PM ET
- ICML 2026 template: https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip
- Sections exactly as in `docs/report_outline.md`, **one `.tex` file per section** (`sections/01_intro.tex`, ...) pulled in with `\input`, so three people can write without conflicts. Plus `refs.bib` and an appendix file.
- Put the outline's bullet points for each section into its file as LaTeX comments.
- Overleaf with an edit link for all three is the easiest for writing at the same time; `report/` in the repo also works. Your call. Post the link (or the branch) in the group.
- Done: it compiles, and all three of us can edit it.

## 2. Figures and tables - by Sat Dec 19, noon ET
Figures (vector PDF, readable at single-column width, one fixed color per method, names exactly as in the outline's Naming section):

| Fig | Content | Source |
|---|---|---|
| 1 | Within- vs between-window variance per method | `results/figures_v2/variance_split.png` and its script |
| 2 | Val MSE per epoch, linear and kNN panels, Ours vs VICReg, mean line ± std band over seeds 0-2 | `results/seeds_summary.md` and the per-epoch files behind it |
| 3 | Variance tree | produced by Fermat's side as `results/figures_v3/variance_tree*.pdf` (Thu); you only place it |
| 4 | Readout comparison: val error per epoch for the `mean`, `std` and `mean + std` readouts, VICReg and Ours (seed 0), random-init levels as gray lines | `results/figures_v3/readout_vs_epoch.pdf` (pushed Dec 16, commit 4eb1d32); you only place it. In the legend and caption use the outline's readout names (`gap` in the file = `mean`, `std only` = `std`) and say "seed 0" |
| Appendix | Error map: val error per (alpha, zeta) cell and per window position | produced by Fermat's side under `results/figures_v3/`; you only place it |
| Appendix | singular value spectrum, per-dimension std, PCA | `results/figures_v2/` |

Tables: LaTeX (booktabs) versions of the tables in `results/report_tables.md` (baselines, main result, ablations, readouts) and `results/compute_table.md` (all pushed by Thu). Table numbers follow the outline (version 2.1): the readout table is Table 4 in the report although `results/report_tables.md` heads it "Table 5", and the compute table is Table 5. In the readout table rename the columns to `mean`, `mean + std`, `std` and keep the row "Input statistics (no encoder)" first. Generate them with a script from those files; do not retype numbers. Best value per column in bold; "seed 0" or "3 seeds" stated in every caption. Readout names are `mean`, `std`, `mean + std` (outline, Naming section); "mean ± std" is only for statistics over seeds.

## 3. Full draft - by Sat Dec 19, 11:59 PM ET
- All section text pasted in, figures and tables placed, references compile.
- Main text within the page limit: 6-8 pages (`project.pdf` section 8); references after the main text, appendix kept short. If over, follow the "6 pages" fallback in the outline.
- Post the PDF in the group. Everyone reads it Sunday.

## 4. Reproducibility package - by Sun Dec 20, 11:59 PM ET
Walk through the "Reproducibility checklist" in `AGENTS.md`; all six items must be true.
- README section "Reproduce": environment, data location, one command per stage (train a method with a seed, export embeddings, score on val, diagnostics, figures, tables).
- Diff against the baseline: `git diff baseline --stat` summary for the appendix, and the tag names used for each results table.
- Archive with what the course asks for beyond code: backbone weights of every reported checkpoint, the `.npz` files, training logs / W&B exports, configs. They are not in git; ask Fermat for the files, put the archive on the team Drive, link it in the README.
- Merge: PR `criterion-v0` -> `setup` -> `main`, Fermat approves. No force-push.

## 5. Submission - Mon Dec 21, by 6 PM ET
- Check the Brightspace "Final Project Submission" page for the exact list of files and upload them.
- Statement of Contributions: collect 2-3 lines from each member (Sunday) and the LLM usage paragraph from Fermat. Rule for every line: it names a concrete piece of work and can be pointed to in the repo or the report (a commit, a file, a section). Ask for that pointer when you collect the lines; a line nobody can point to is left out. All three members read the final section before submission.
- Post a screenshot of the submitted page in the group.

## Done means
The PDF compiles from the repo or Overleaf, every number in it traces to a file in `results/`, the checklist in `AGENTS.md` passes, and the submission screenshot is in the group.
