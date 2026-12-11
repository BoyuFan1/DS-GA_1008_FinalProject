# Figures + report + video slides task

Owner: teammate B. Read `AGENTS.md` first (team rules); `docs/hpc_task.md` has the team split. Everything below can start **now**: none of it waits for the HPC runs.

Work on your own branch (`figures-report`), open a PR into `setup` when a part is ready.

## Deadlines
- **Sat Dec 12, 11:59 PM ET**: 4-minute presentation video + our `.npz` + the `score.py --test` receipt.
- **Mon Dec 21**: report (ICML 2026 template, 6-8 pages) + code and artifacts.

## 1. Figures (start tonight, re-run when HPC results land)
Data: `git pull` the `setup` branch. Every finished run writes small, plot-ready files to `results/<run_name>/` (MSE numbers, singular value spectrum, per-dim std, RankMe for pooled and token embeddings, 2-D PCA coordinates with alpha/zeta labels). Already there or arriving tonight: the random-init floor and the local seed-0 runs (VICReg ~10:30 PM ET Thu, SIGReg ~1:20 AM, no-reg ~4:10 AM, SVReg ~7 AM Fri). If a file you need is missing, ask Fermat instead of recomputing it.

Write **one** script, `scripts/make_figures.py`, that regenerates every figure from `results/` using `analysis/plots.py` (same style everywhere; one fixed color per method). Output PNG + PDF to `report/figures/`.
1. **Singular value spectrum**: all methods + random init on one log-scale plot (pooled embeddings).
2. **Pooled vs token RankMe**: grouped bars per method. This is the core evidence of our story (does the regularizer keep within-image variety while the pooled vectors, which the probes see, collapse?).
3. **Sorted per-dimension std** per method.
4. **Probe MSE**: alpha and zeta **separately**, linear and kNN, one group per method, with a horizontal line at the random-init floor. Error bars (mean ± std over seeds 0/1/2) once the HPC runs exist; single points until then.
5. **PCA 2-D** of pooled val embeddings, colored by alpha and (separately) by zeta, one panel per method.

## 2. Report skeleton (`report/`)
- ICML 2026 style: https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip
- Sections with 2-3 bullet notes each, no polished prose yet: Introduction; Related work (start from `docs/related_work.md`); Setup (data, JEPA, probes, compute); Baselines and their failure modes; Our criterion (placeholder); Experiments and ablations; Compute accounting; Limitations; **Statement of Contributions**; **LLM usage** (both required by the course).
- Make sure it compiles; `\includegraphics` the figures from `report/figures/`.

## 3. Video slides skeleton (4 minutes)
One slide per block, placeholders where results go:
1. Problem (~40 s): JEPA, collapse, why the anti-collapse term matters.
2. Setup (~40 s): active_matter, encoder/predictor, linear + kNN probes on alpha/zeta, random-init floor.
3. Baseline diagnosis (~70 s): figures 1, 2, 4; what each regularizer actually constrains.
4. Our idea (~60 s): placeholder, filled Friday.
5. Next steps (~10 s).

Never run `score.py --test`.
