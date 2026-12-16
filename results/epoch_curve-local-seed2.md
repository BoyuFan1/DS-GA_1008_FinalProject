# Per-epoch val probe curve (seed 2, runs local)

Written by `scripts/epoch_curve.py`. Every row: the encoder saved after that many epochs of the
15-epoch schedule (ConvEncoder_<E-1>.pth; 15 = last.pt), exported in eval mode without input noise, probed
by score.py on **val** (never --test). mean = (linear + kNN) / 2. RankMe pooled and between share from
`analysis/collapse.py` on val. source: the results folder (reused or new).

## pooledvc-s4

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.2794 | 0.3551 | 0.0995 | 0.6106 | 0.3173 | 20.12 | 0.1818 | pooledvc-s4-ep2-local |
| 4 | 0.2543 | 0.3141 | 0.0534 | 0.5748 | 0.2842 | 29.06 | 0.1311 | pooledvc-s4-ep4-local |
| 6 | 0.2634 | 0.2861 | 0.0726 | 0.4996 | 0.2748 | 51.34 | 0.1056 | pooledvc-s4-ep6-local |
| 8 | 0.2558 | 0.2620 | 0.1172 | 0.4069 | **0.2589** | 72.17 | 0.0863 | pooledvc-s4-ep8-local |
| 10 | 0.2495 | 0.2748 | 0.1589 | 0.3908 | 0.2621 | 81.18 | 0.0763 | pooledvc-s4-ep10-local |
| 12 | 0.2621 | 0.2999 | 0.1953 | 0.4044 | 0.2810 | 86.09 | 0.0715 | pooledvc-s4-ep12-local |
| 14 | 0.2624 | 0.3050 | 0.2065 | 0.4035 | 0.2837 | 87.43 | 0.0703 | pooledvc-s4-ep14-local |
| 15 | 0.2628 | 0.3075 | 0.2077 | 0.4072 | 0.2852 | 87.57 | 0.0700 | pooledvc-s4-ep15-local |

## vicreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.4088 | 0.3674 | 0.1388 | 0.5961 | 0.3881 | 43.41 | 0.0251 | vicreg-ep2-local |
| 4 | 0.3902 | 0.3905 | 0.2879 | 0.4932 | 0.3903 | 53.95 | 0.0154 | vicreg-ep4-local |
| 6 | 0.2922 | 0.2755 | 0.1942 | 0.3567 | 0.2839 | 66.09 | 0.0081 | vicreg-ep6-local |
| 8 | 0.3003 | 0.2612 | 0.1929 | 0.3295 | **0.2807** | 67.44 | 0.0054 | vicreg-ep8-local |
| 10 | 0.3210 | 0.2667 | 0.2044 | 0.3290 | 0.2939 | 63.14 | 0.0049 | vicreg-ep10-local |
| 12 | 0.3202 | 0.2710 | 0.2108 | 0.3313 | 0.2956 | 61.52 | 0.0046 | vicreg-ep12-local |
| 14 | 0.3232 | 0.2722 | 0.2150 | 0.3294 | 0.2977 | 60.48 | 0.0046 | vicreg-ep14-local |
| 15 | 0.3234 | 0.2727 | 0.2143 | 0.3312 | 0.2981 | 60.51 | 0.0045 | vicreg-ep15-local |

## Best epoch by val mean per method

Same rule for every method: the saved epoch with the lowest val mean (bold above).

| method | best epoch | linear | kNN | mean | mean at 15 | epochs evaluated |
|---|---|---|---|---|---|---|
| pooledvc-s4 | 8 | 0.2558 | 0.2620 | **0.2589** | 0.2852 | 2, 4, 6, 8, 10, 12, 14, 15 |
| vicreg | 8 | 0.3003 | 0.2612 | **0.2807** | 0.2981 | 2, 4, 6, 8, 10, 12, 14, 15 |
