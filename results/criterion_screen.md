# Criterion v0 (pooled_vc) screening (val, seed 0)

Written by `scripts/run_queue_criterion.py` after every run (docs/criterion_v0_spec.md). All numbers are
val (score.py without --test): MSE of the linear and kNN probes on z-scored alpha and zeta; **mean** =
(linear + kNN) / 2, the ranking rule. 6-epoch rows: 6 epochs of the 15-epoch cosine schedule; the baseline
references (`<baseline>-ep6`) are the baselines' own ConvEncoder_5.pth, not retrained. between share =
pooled variance / token variance (`analysis.collapse.between_share`). pooled cov: cov_mode x pooled
cov_coeff (off: use_cov false). W&B: logging mode of the run
(offline runs are synced later). commit: last commit of the code the queue runs (+dirty: uncommitted changes to it).

## 6-epoch runs, sorted by mean

| run | stage | epochs | coeff | pooled cov | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | mean | RankMe pooled | RankMe tokens | between share | val loss | GPU h | W&B | commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooledvc-s4-ep6 | 1 | 6 | 45 | cov x 1 | 0.1241 | 0.3903 | 0.2572 | 0.0918 | 0.4516 | 0.2717 | **0.2644** | 56.89 | 99.97 | 0.0915 | 42.9374 | 1.11 | online | 98b1e62 |
| vicreg-ep6 | refs | 6 | - | - | 0.1650 | 0.4035 | 0.2842 | 0.1866 | 0.3496 | 0.2681 | **0.2762** | 64.67 | 121.16 | 0.0082 | 6.2607 | - | - | bf5b911 |
| pooledvc-s1-ep6 | 1 | 6 | 45 | cov x 1 | 0.1258 | 0.4765 | 0.3012 | 0.2171 | 0.4868 | 0.3520 | **0.3266** | 22.93 | 78.87 | 0.1057 | 49.2248 | 1.09 | online | 16b502b |
| noreg-ep6 | refs | 6 | - | - | 0.1661 | 0.4727 | 0.3194 | 0.3881 | 0.3029 | 0.3455 | **0.3325** | 19.82 | 66.92 | 0.0198 | 0.0001 | - | - | bf5b911 |
| pooledvc-s7-ep6 | 1 | 6 | 13.5 | cov x 1 | 0.2824 | 0.3739 | 0.3282 | 0.4005 | 0.4083 | 0.4044 | **0.3663** | 30.12 | 86.66 | 0.0784 | 19.0456 | 1.11 | online | 98b1e62 |
| sigreg-ep6 | refs | 6 | - | - | 0.1672 | 0.4434 | 0.3053 | 0.3202 | 0.5345 | 0.4274 | **0.3664** | 2.41 | 6.20 | 0.0626 | 0.6986 | - | - | bf5b911 |
| svreg-ep6 | refs | 6 | - | - | 0.1670 | 0.4113 | 0.2892 | 0.5005 | 0.5907 | 0.5456 | **0.4174** | 9.49 | 19.43 | 0.0291 | 0.2215 | - | - | bf5b911 |
| pooledvc-s6-ep6 | 1 | 6 | 45 | cov x 25 | 0.2604 | 0.4568 | 0.3586 | 0.4620 | 0.5168 | 0.4894 | **0.4240** | 52.30 | 91.69 | 0.0649 | 55.6530 | 1.11 | online | 98b1e62 |
| pooledvc-s3-ep6 | 1 | 6 | 45 | off | 0.2345 | 0.4925 | 0.3635 | 0.4253 | 0.6451 | 0.5352 | **0.4494** | 3.01 | 5.49 | 0.0266 | 85.4388 | 1.10 | online | 98b1e62 |
| pooledvc-s2-ep6 | 1 | 6 | 45 | cov x 1 | 0.3683 | 0.4136 | 0.3910 | 0.5385 | 0.5560 | 0.5473 | **0.4692** | 9.55 | 18.89 | 0.0283 | 44.2114 | 1.14 | online | 16b502b |
| pooledvc-s5-ep6 | 1 | 6 | 45 | corr x 1 | 0.3127 | 0.5915 | 0.4521 | 0.2402 | 0.9260 | 0.5831 | **0.5176** | 97.95 | 73.59 | 0.0008 | 126.0933 | 1.11 | online | 98b1e62 |

## Full runs (15 epochs), sorted by mean

| run | stage | epochs | coeff | pooled cov | linear α | linear ζ | linear | kNN α | kNN ζ | kNN | mean | RankMe pooled | RankMe tokens | between share | val loss | GPU h | W&B | commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooledvc-s1 | 2 | 15 | 45 | cov x 1 | 0.1029 | 0.4105 | 0.2567 | 0.1209 | 0.5061 | 0.3135 | **0.2851** | 15.38 | 67.94 | 0.1961 | 55.8472 | 3.25 | online | 1988c1f |
| pooledvc-s4 | 2 | 15 | 45 | cov x 1 | 0.1096 | 0.4865 | 0.2981 | 0.3433 | 0.4864 | 0.4149 | **0.3565** | 89.18 | 116.48 | 0.0653 | 42.4377 | 2.76 | online | 98b1e62 |

## Decisions

- 12-11 22:55 Plan change after S1 (decided at the 12-11 review; code and configs at runs-v3b, 98b1e62): S1 raised between share from 0.8% (vicreg-ep6) to 10.6% but pooled RankMe fell from 64.7 to 22.9, and its mean (0.3266) is worse than vicreg-ep6 (0.2762). The pooled cov term works on raw covariances, whose entries scale with std^2, and at init its gradient was ~2% of the pooled gradient (0.0061 vs 0.308 for the var term, results/calibration/). So after S4 the queue runs S5 = S1 with cov_mode corr (centered columns divided by their detached std), S6 = S1 with pooled cov_coeff 25, S7 = S1 with coeff 13.5, 6 epochs each, then promotes the top-1 and then the top-2 of S1-S7 by mean to 15 epochs. The spec's stage 2 (top-2 of S1-S4) and stage 3 (coeff sweep 13.5 / 135 / 450 of the top-1) are dropped; S7 is the sweep's 0.3c point. Bookkeeping: pooledvc-s2-ep6 trained on 16b502b (it started before runs-v3b; cov_mode cov is the unchanged default), so its commit column says 16b502b; the W&B column of pooledvc-s1-ep6, pooledvc-s2-ep6 is corrected to online (the first queue version recorded a run as offline whenever its first attempt finished).
- 12-12 05:06 stage 2 promotes pooledvc-s4, pooledvc-s1 (stage-1 ranking by mean: s4, s1, s7, s6, s3, s2, s5)
- 12-12 10:42 stage 2 promotes pooledvc-s4, pooledvc-s1 (stage-1 ranking by mean: s4, s1, s7, s6, s3, s2, s5)
- 12-12 16:22 stage 2 promotes pooledvc-s4, pooledvc-s1 (stage-1 ranking by mean: s4, s1, s7, s6, s3, s2, s5)
