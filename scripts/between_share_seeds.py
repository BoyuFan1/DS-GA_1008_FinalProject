"""Between-window variance share on val per seed (0, 1, 2) at each method's frozen best epoch.

Usage: python scripts/between_share_seeds.py [--out results/between_share_seeds.md]

share = sum_c var(pooled)_c / sum_c var(tokens)_c (scripts/variance_split.py: split, i.e.
analysis.collapse.variance_split), from the val dim_std_pooled.csv / dim_std_tokens.csv already in the results
folders: seed 0 in results/<method>-ep<E>/seed0/ (E = 15: results/<method>/seed0/), seeds 1-2 in
results/<method>-ep<E>-local/seed<k>/ (scripts/epoch_curve.py --suffix local). Also the median of the pooled
per-dim std for MEDIAN_METHODS. Seed 0 is checked against Table 1 (SEED0_CHECK, to 1e-4) before anything is
written. No checkpoint, GPU or --test needed.
"""

import argparse
from pathlib import Path

import numpy as np

from variance_split import BEST, FINAL_EPOCH, LABELS, RESULTS, split, std_column

METHODS = ("vicreg", "pooledvc-s4", "noreg", "sigreg", "svreg")
SEEDS = (0, 1, 2)
MEDIAN_METHODS = ("noreg", "vicreg")
SEED0_CHECK = {"vicreg": 0.0052, "pooledvc-s4": 0.0915}   # Table 1 (seed 0), 4 decimals
TOLERANCE = 1e-4
NOTE = ("SIGReg seed 1 is the outlier: from epoch 10 on its pooled RankMe is 1.7-1.8 (results/epoch_curve-local-seed1.md),"
        "\nso its large share is variance on about one pooled direction, not a spread over many dims.")


def folder(method: str, seed: int) -> Path:
    epoch = BEST[method]
    if seed == 0:
        return RESULTS / (method if epoch == FINAL_EPOCH else f"{method}-ep{epoch}") / "seed0"
    return RESULTS / f"{method}-ep{epoch}-local" / f"seed{seed}"


def share(method: str, seed: int) -> float:
    parts = split(folder(method, seed))
    if parts is None:
        raise FileNotFoundError(f"no dim_std csvs in {folder(method, seed)}")
    within, between = parts
    return between / (within + between)


def mean_std(values: list[float], spec: str) -> str:
    """mean +- sample std (ddof=1) over the seeds."""
    v = np.asarray(values)
    return f"**{v.mean():{spec}} ± {v.std(ddof=1):{spec}}**"


def render(shares: dict[str, list[float]], medians: dict[str, list[float]]) -> str:
    out = ["# Between-window variance share on val, seeds 0-2", "",
           "Written by `scripts/between_share_seeds.py` (analysis only: no training, no `--test`).",
           "share = sum over dims of the pooled (per-window) variance / sum over dims of the per-position token",
           "variance, the definition of `scripts/variance_split.py` (`analysis.collapse.variance_split`); val split,",
           "read from `dim_std_pooled.csv` / `dim_std_tokens.csv` of each results folder (no new export). Each method at",
           "its frozen seed-0 best epoch. Seed 0: `results/<method>-ep<E>/seed0/` (E = 15: `results/<method>/seed0/`);",
           "seeds 1-2: `results/<method>-ep<E>-local/seed<k>/`. ± is the sample std over the 3 seeds (n - 1).",
           f"Seed 0 reproduces Table 1 (VICReg {SEED0_CHECK['vicreg']}, Ours {SEED0_CHECK['pooledvc-s4']}) to {TOLERANCE:g}.", "",
           "## Between-window share", "",
           "| method | epoch | seed 0 | seed 1 | seed 2 | mean ± std |", "|---|---|---|---|---|---|"]
    for method, v in shares.items():
        out.append(f"| {LABELS[method]} | {BEST[method]} | " + " | ".join(f"{x:.4f}" for x in v)
                   + f" | {mean_std(v, '.4f')} |")
    out += ["", NOTE, "", "## Median of the pooled per-dim std (val)", "",
            "Median over the 128 dims of `dim_std_pooled.csv` (population std of each dim of the pooled embedding).", "",
            "| method | epoch | seed 0 | seed 1 | seed 2 | mean ± std |", "|---|---|---|---|---|---|"]
    for method, v in medians.items():
        out.append(f"| {LABELS[method]} | {BEST[method]} | " + " | ".join(f"{x:.3g}" for x in v)
                   + f" | {mean_std(v, '.3g')} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RESULTS / "between_share_seeds.md")
    args = ap.parse_args()
    for method, expected in SEED0_CHECK.items():
        got = share(method, 0)
        if abs(got - expected) > TOLERANCE:
            raise SystemExit(f"STOP: seed-0 share of {method} is {got:.5f}, Table 1 has {expected}")
        print(f"seed-0 check {method}: {got:.5f} (Table 1 {expected})")
    shares = {m: [share(m, s) for s in SEEDS] for m in METHODS}
    medians = {m: [float(np.median(std_column(folder(m, s) / "dim_std_pooled.csv"))) for s in SEEDS]
               for m in MEDIAN_METHODS}
    text = render(shares, medians)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
