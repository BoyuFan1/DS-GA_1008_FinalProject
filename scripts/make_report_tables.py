"""The report's three tables, read from results/ (no hand-typed numbers). A4 of docs/report_analysis_spec.md.

Usage: python scripts/make_report_tables.py   -> results/report_tables.md

Sources: probe.json (score.py, val) and collapse.json (analysis/collapse.py) of each checkpoint's results folder
(results/<method>-ep<E>/seed0/, results/<method>/seed0/ for E = 15, results/<method>-ep<E>-local/seed<k>/ for seeds
1-2), the test means of results/test_table.md (seed 0, one score.py --test per encoder, run by a human), and the
pooled_reg / VICReg settings of configs/pooledvc-s*.yaml for the ablation labels.
  Table 1: every method at its frozen best epoch, seed 0, plus val mean +- std over the seeds that exist there.
  Table 2: Ours vs VICReg over seeds 0-2, at the frozen epochs and at each seed's own best epoch.
  Table 3: the 6-epoch screening of our criterion's variants against VICReg at 6 epochs.
"""

import json
import re
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "report_tables.md"
FINAL_EPOCH = 15
EPOCHS = (2, 4, 6, 8, 10, 12, 14, 15)   # the epochs scripts/epoch_curve.py evaluates
SEEDS = (0, 1, 2)
FROZEN = {"random_init": 0, "noreg": 8, "vicreg": 8, "sigreg": 10, "svreg": 15, "pooledvc-s4": 6}   # frozen Dec 12
NAMES = {"random_init": "Random init", "noreg": "No reg.", "vicreg": "VICReg", "sigreg": "SIGReg", "svreg": "SVReg",
         "pooledvc-s4": "Ours (pooled VC)"}
VARIANTS = ("pooledvc-s4", "pooledvc-s1", "pooledvc-s2", "pooledvc-s3", "pooledvc-s5", "pooledvc-s6", "pooledvc-s7")


def folder(method: str, epoch: int, seed: int) -> Path:
    """Results folder of one checkpoint (layout of scripts/run_pipeline.py and scripts/epoch_curve.py)."""
    if method == "random_init":
        return REPO / "results" / "random_init" / f"seed{seed}"
    if seed:
        return REPO / "results" / f"{method}-ep{epoch}-local" / f"seed{seed}"
    return REPO / "results" / (method if epoch == FINAL_EPOCH else f"{method}-ep{epoch}") / f"seed{seed}"


def row(method: str, epoch: int, seed: int) -> dict | None:
    """val probes and collapse numbers of one checkpoint, or None if it has no results."""
    d = folder(method, epoch, seed)
    if not (d / "probe.json").exists():
        return None
    probe = json.loads((d / "probe.json").read_text())
    collapse = json.loads((d / "collapse.json").read_text())
    return {"epoch": epoch, "seed": seed, **{f"{p}_{t}": probe[p][t] for p in ("linear", "knn") for t in ("alpha", "zeta", "mean")},
            "mean": (probe["linear"]["mean"] + probe["knn"]["mean"]) / 2, "rankme_pooled": collapse["pooled"]["rankme"],
            "rankme_tokens": collapse["tokens"]["rankme"], "between_share": collapse["between_share"],
            "source": str(d.relative_to(REPO)).replace("\\", "/")}


def test_means() -> dict[str, float]:
    """{display name: test mean} from the table rows of results/test_table.md."""
    out = {}
    for line in (REPO / "results" / "test_table.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if len(cells) == 10 and cells[0] in NAMES.values():
            out[cells[0]] = float(cells[8])
    return out


def pm(values: list[float], digits: int = 4) -> str:
    """mean +- sample std (ddof=1) with n, or the single value."""
    v = np.array(values)
    if len(v) < 2:
        return f"{v[0]:.{digits}f} (n=1)" if len(v) else "-"
    return f"{v.mean():.{digits}f} +- {v.std(ddof=1):.{digits}f} (n={len(v)})"


def own_best(method: str, seed: int) -> dict | None:
    """The epoch with the lowest val mean over EPOCHS (ties: the earlier epoch), the rule of epoch_curve.best."""
    rows = [r for e in EPOCHS if (r := row(method, e, seed))]
    return min(rows, key=lambda r: (r["mean"], r["epoch"])) if rows else None


def table1(tests: dict[str, float]) -> list[str]:
    out = ["## Table 1: every method at its frozen best epoch (seed 0)", "",
           "Val unless marked test. Best epoch = lowest val mean over the saved epochs, frozen on Dec 12 before any test "
           "run. RankMe on the val embeddings: pooled (the 128-d probe input) and per-position (every spatial position "
           "of the feature map). between share = pooled variance / per-position variance (`analysis.collapse."
           "between_share`). Last column: val mean over the seeds that have this epoch (seeds 1-2 local runs).", "",
           "| method | epoch | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | val mean | test mean | RankMe pooled "
           "| RankMe per-position | between share | val mean over seeds |", "|" + "---|" * 14]
    for method, epoch in FROZEN.items():
        r = row(method, epoch, 0)
        seeds = [s["mean"] for k in SEEDS if (s := row(method, epoch, k))]
        test = tests.get(NAMES[method])
        out.append(f"| {NAMES[method]} | {epoch} | {r['linear_alpha']:.4f} | {r['linear_zeta']:.4f} | {r['linear_mean']:.4f} "
                   f"| {r['knn_alpha']:.4f} | {r['knn_zeta']:.4f} | {r['knn_mean']:.4f} | **{r['mean']:.4f}** "
                   f"| {'-' if test is None else f'{test:.5f}'} | {r['rankme_pooled']:.1f} | {r['rankme_tokens']:.1f} "
                   f"| {r['between_share']:.4f} | {pm(seeds)} |")
    out += ["", "Random init: no training, so no test run. Test mean = (linear + kNN) / 2 from `results/test_table.md`."]
    return out


def table2(tests: dict[str, float]) -> list[str]:
    out = ["## Table 2: Ours vs VICReg over seeds 0-2 (val; test seed 0 only)", "",
           "Frozen epoch: the seed-0 best epoch (Ours 6, VICReg 8), the comparison to quote. Own best epoch: each seed's "
           "lowest val mean, which picks and reports on the same split and is therefore optimistic. mean +- sample std "
           "over seeds.", "",
           "| method | epochs | linear | kNN | val mean | per seed (val mean) | test mean (seed 0, frozen epoch) |",
           "|---|---|---|---|---|---|---|"]
    for method in ("pooledvc-s4", "vicreg"):
        frozen = [r for k in SEEDS if (r := row(method, FROZEN[method], k))]
        best = [r for k in SEEDS if (r := own_best(method, k))]
        for label, rows in ((f"frozen {FROZEN[method]}", frozen),
                            ("own best " + " / ".join(str(r["epoch"]) for r in best), best)):
            per_seed = " / ".join(f"{r['mean']:.4f}" for r in rows)
            out.append(f"| {NAMES[method]} | {label} | {pm([r['linear_mean'] for r in rows])} | {pm([r['knn_mean'] for r in rows])} "
                       f"| **{pm([r['mean'] for r in rows])}** | {per_seed} "
                       f"| {tests[NAMES[method]]:.5f} |")
    return out


def describe(cfg: dict) -> dict[str, str]:
    """A variant's settings, read from its config: token VICReg coefficients, pooled terms, coefficient, queue."""
    reg, model = cfg["train"]["pooled_reg"], cfg["train"]
    token = f"{model['std_coeff']:g} / {model['cov_coeff']:g}" if model["std_coeff"] or model["cov_coeff"] else "off"
    cov = (f"{reg.get('cov_mode', 'cov')} x {reg['cov_coeff']:g}") if reg["use_cov"] else "off"
    return {"token": token, "pooled_var": f"{reg['var_coeff']:g}", "pooled_cov": cov, "coeff": f"{reg['coeff']:g}",
            "queue": f"on ({reg['queue_size']})" if reg["queue_size"] else "off"}


def based_on(name: str, settings: dict[str, dict[str, str]]) -> str:
    """How a variant differs from s1 (the first variant), from the configs; s4 is the final method."""
    if name == "pooledvc-s1":
        return "first variant: token VICReg kept, pooled terms added, with queue"
    diffs = [f"{k} {settings['pooledvc-s1'][k]} -> {v}" for k, v in settings[name].items() if v != settings["pooledvc-s1"][k]]
    return ("final method; " if name == "pooledvc-s4" else "") + "s1 with " + ", ".join(diffs)


def table3() -> list[str]:
    settings = {v: describe(yaml.safe_load((REPO / "configs" / f"{v}.yaml").read_text())) for v in VARIANTS}
    out = ["## Table 3: 6-epoch screening of the criterion's variants (val, seed 0)", "",
           "Each variant trained 6 epochs of the 15-epoch cosine schedule; VICReg at 6 epochs is its own checkpoint after "
           "6 epochs (not retrained). token VICReg = std / cov coefficients of the per-position VICReg term; pooled var, "
           "pooled cov = the terms of our criterion on the pooled vectors (cov: covariance, corr: correlation; x = its "
           "weight); coeff = the criterion's overall weight; queue = pooled statistics over a queue of past batches "
           "(size) or the current batch only. Settings and the `based on` column are read from `configs/`.", "",
           "| variant | token VICReg | pooled var | pooled cov | coeff | queue | based on | linear | kNN | val mean "
           "| RankMe pooled | between share |", "|" + "---|" * 12]
    for v in VARIANTS:
        r, s = row(v, 6, 0), settings[v]
        out.append(f"| {v.replace('pooledvc-', '')} | {s['token']} | {s['pooled_var']} | {s['pooled_cov']} | {s['coeff']} "
                   f"| {s['queue']} | {based_on(v, settings)} | {r['linear_mean']:.4f} | {r['knn_mean']:.4f} "
                   f"| **{r['mean']:.4f}** | {r['rankme_pooled']:.1f} | {r['between_share']:.4f} |")
    r = row("vicreg", 6, 0)
    out.append(f"| VICReg (reference) | 40 / 2 | - | - | - | - | baseline at 6 epochs | {r['linear_mean']:.4f} "
               f"| {r['knn_mean']:.4f} | **{r['mean']:.4f}** | {r['rankme_pooled']:.1f} | {r['between_share']:.4f} |")
    return out


def check_vicreg_token_coeffs() -> None:
    """The VICReg reference row states 40 / 2: assert configs/vicreg.yaml says so."""
    t = yaml.safe_load((REPO / "configs" / "vicreg.yaml").read_text())["train"]
    assert (t["std_coeff"], t["cov_coeff"]) == (40, 2), f"configs/vicreg.yaml has std/cov {t['std_coeff']}/{t['cov_coeff']}"


def main() -> None:
    check_vicreg_token_coeffs()
    tests = test_means()
    text = ["# Report tables", "",
            "Written by `scripts/make_report_tables.py` from `results/` (no hand-typed numbers). MSE of score.py's "
            "linear and kNN probes on z-scored alpha and zeta; mean = (linear + kNN) / 2; lower is better.", "",
            *table1(tests), "", *table2(tests), "", *table3(), ""]
    OUT.write_text(re.sub(r"\n{3,}", "\n\n", "\n".join(text)), encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
