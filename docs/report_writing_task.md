# Report writing task (owner: Liangyu)

Goal: write the parts of the final report that describe the context and the setup. Read `AGENTS.md` and `docs/report_outline.md` first; the outline has the facts and the page budget for each section. Fine to hand this file to your own AI assistant, but you check every fact and every citation yourself.

**Deadline: Thu Dec 17, 11:59 PM ET.** The other sections build on yours and the full draft is assembled Saturday, so this date is hard. Post in the group when it is done, or earlier if you are stuck.

## What to deliver

| # | Piece | Length | Main sources |
|---|---|---|---|
| 1 | §2 Related work | about 0.5 page (~350 words) | `docs/related_work.md`, the papers themselves |
| 2 | §3 Setup | about 0.7 page (~500 words) | `configs/`, `ENV.md`, `score.py`, `results/smoke_test.md`, `results/baselines.md`, facts list in the outline |
| 3 | §8 Compute and reproducibility text | 3-4 sentences around the compute table (Table 5 in the outline) | `results/compute_table.md` (appears on branch `criterion-v0` by Thu) |
| 4 | Ethics / broader impact paragraph for §7 | ~100 words | - |
| 5 | `refs.bib` | every paper cited anywhere in §1-§3 | arXiv / publisher pages |
| 6 | Your own lines for the Statement of Contributions | 2-3 lines, by Sun Dec 20 | - |

Where: the section files of the report skeleton Boyu shares in the group by Wed night (one `.tex` file per section). If the skeleton is not there yet, write in plain `.tex` files with the same names and paste them in later; do not wait for it.

## Rules
- **LLM rule from the course** (`project.pdf` section 6): LLMs are allowed as a tool, but "you are responsible for every claim and reference in the report. Reports that read like AI slop, with unsupported claims or invented references, will be penalized." Rewrite any AI draft in your own words and keep it plain and specific.
- **Citations**: open each paper's arXiv or publisher page and copy the BibTeX from there. No entry written from memory or by an AI without you opening the page. Papers to cover are listed in §2 of the outline; cite a paper only if the text actually uses it.
- **Numbers**: every number in §3 and §8 comes from a file in the repo. Put the file path in a LaTeX comment next to it, e.g. `% results/baselines.md`. The numbers in the outline are marked `[check]`: verify each against the repo, and tell the group if one is wrong.
- **Names**: method names exactly as in the outline's Naming section.
- Do not describe our method or results (§4-§7); those sections are written separately. One sentence of positioning at the end of §2 is enough ("unlike X, we regularize the pooled vectors the probes read").
- Never run `score.py --test`. This task needs no GPU and no training.

## Done means
1. All five pieces are in the skeleton and it compiles.
2. Each section is within its length budget.
3. Every `\cite` resolves, and every BibTeX entry was copied from the source page.
4. Every number has a source-file comment.
