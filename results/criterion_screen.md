# Criterion v0 (pooled_vc) screening (val, seed 0)

Written by `scripts/run_queue_criterion.py` after every run (docs/criterion_v0_spec.md). All numbers are
val (score.py without --test): MSE of the linear and kNN probes on z-scored alpha and zeta; **mean** =
(linear + kNN) / 2, the ranking rule. 6-epoch rows: 6 epochs of the 15-epoch cosine schedule; the baseline
references (`<baseline>-ep6`) are the baselines' own ConvEncoder_5.pth, not retrained. between share =
pooled variance / token variance (`analysis.collapse.between_share`). W&B: logging mode of the run
(offline runs are synced later). commit: last commit of the code the queue runs (+dirty: uncommitted changes to it).

## 6-epoch runs, sorted by mean

| run | stage | epochs | coeff | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | mean | RankMe pooled | RankMe tokens | between share | val loss | GPU h | W&B | commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vicreg-ep6 | refs | 6 | - | 0.1650 | 0.4035 | 0.2842 | 0.1866 | 0.3496 | 0.2681 | **0.2762** | 64.67 | 121.16 | 0.0082 | 6.2607 | - | - | bf5b911 |
| pooledvc-s1-ep6 | 1 | 6 | 45 | 0.1258 | 0.4765 | 0.3012 | 0.2171 | 0.4868 | 0.3520 | **0.3266** | 22.93 | 78.87 | 0.1057 | 49.2248 | 1.09 | offline | 16b502b |
| noreg-ep6 | refs | 6 | - | 0.1661 | 0.4727 | 0.3194 | 0.3881 | 0.3029 | 0.3455 | **0.3325** | 19.82 | 66.92 | 0.0198 | 0.0001 | - | - | bf5b911 |
| sigreg-ep6 | refs | 6 | - | 0.1672 | 0.4434 | 0.3053 | 0.3202 | 0.5345 | 0.4274 | **0.3664** | 2.41 | 6.20 | 0.0626 | 0.6986 | - | - | bf5b911 |
| svreg-ep6 | refs | 6 | - | 0.1670 | 0.4113 | 0.2892 | 0.5005 | 0.5907 | 0.5456 | **0.4174** | 9.49 | 19.43 | 0.0291 | 0.2215 | - | - | bf5b911 |
| pooledvc-s2-ep6 | 1 | 6 | 45 | 0.3683 | 0.4136 | 0.3910 | 0.5385 | 0.5560 | 0.5473 | **0.4692** | 9.55 | 18.89 | 0.0283 | 44.2114 | 1.14 | offline | 98b1e62 |

## Full runs (15 epochs), sorted by mean

(none yet)

## Decisions

(none yet)
