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

## sigreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3804 | 0.7587 | 0.4824 | 1.0350 | 0.5696 | 85.90 | 0.0121 | sigreg-ep2-local |
| 4 | 0.3288 | 0.5325 | 0.4180 | 0.6470 | 0.4306 | 4.44 | 0.0286 | sigreg-ep4-local |
| 6 | 0.2675 | 0.4260 | 0.3312 | 0.5208 | 0.3468 | 2.29 | 0.0843 | sigreg-ep6-local |
| 8 | 0.2540 | 0.4116 | 0.3059 | 0.5172 | 0.3328 | 2.08 | 0.0951 | sigreg-ep8-local |
| 10 | 0.2433 | 0.3931 | 0.2831 | 0.5031 | 0.3182 | 1.95 | 0.0998 | sigreg-ep10-local |
| 12 | 0.2404 | 0.3825 | 0.2695 | 0.4955 | 0.3115 | 1.89 | 0.0963 | sigreg-ep12-local |
| 14 | 0.2379 | 0.3830 | 0.2722 | 0.4938 | 0.3105 | 1.87 | 0.0927 | sigreg-ep14-local |
| 15 | 0.2366 | 0.3820 | 0.2715 | 0.4925 | **0.3093** | 1.87 | 0.0928 | sigreg-ep15-local |

## svreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.4049 | 0.5694 | 0.4442 | 0.6947 | 0.4871 | 12.78 | 0.0155 | svreg-ep2-local |
| 4 | 0.3499 | 0.5222 | 0.4404 | 0.6039 | 0.4360 | 10.64 | 0.0239 | svreg-ep4-local |
| 6 | 0.3111 | 0.5064 | 0.4555 | 0.5573 | 0.4087 | 9.87 | 0.0285 | svreg-ep6-local |
| 8 | 0.2875 | 0.4916 | 0.4463 | 0.5369 | 0.3895 | 9.44 | 0.0313 | svreg-ep8-local |
| 10 | 0.2726 | 0.4883 | 0.4507 | 0.5260 | 0.3805 | 9.06 | 0.0334 | svreg-ep10-local |
| 12 | 0.2653 | 0.4933 | 0.4702 | 0.5164 | 0.3793 | 8.67 | 0.0364 | svreg-ep12-local |
| 15 | 0.2618 | 0.4893 | 0.4762 | 0.5024 | **0.3755** | 8.48 | 0.0379 | svreg-ep15-local |

## noreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3773 | 0.6859 | 0.4038 | 0.9679 | 0.5316 | 87.21 | 0.0097 | noreg-ep2-local |
| 4 | 0.4035 | 0.4995 | 0.4417 | 0.5572 | 0.4515 | 25.78 | 0.0203 | noreg-ep4-local |
| 6 | 0.3773 | 0.4255 | 0.4713 | 0.3798 | 0.4014 | 12.60 | 0.0194 | noreg-ep6-local |
| 8 | 0.3736 | 0.3931 | 0.3522 | 0.4340 | **0.3833** | 43.18 | 0.0008 | noreg-ep8-local |
| 10 | 0.4495 | 0.4366 | 0.4003 | 0.4730 | 0.4430 | 37.58 | 0.0009 | noreg-ep10-local |
| 12 | 0.4721 | 0.4143 | 0.2999 | 0.5287 | 0.4432 | 37.19 | 0.0009 | noreg-ep12-local |
| 14 | 0.4731 | 0.3986 | 0.2877 | 0.5096 | 0.4359 | 39.06 | 0.0009 | noreg-ep14-local |
| 15 | 0.4735 | 0.4006 | 0.2870 | 0.5143 | 0.4370 | 39.44 | 0.0010 | noreg-ep15-local |

## Best epoch by val mean per method

Same rule for every method: the saved epoch with the lowest val mean (bold above).

| method | best epoch | linear | kNN | mean | mean at 15 | epochs evaluated |
|---|---|---|---|---|---|---|
| pooledvc-s4 | 8 | 0.2558 | 0.2620 | **0.2589** | 0.2852 | 2, 4, 6, 8, 10, 12, 14, 15 |
| vicreg | 8 | 0.3003 | 0.2612 | **0.2807** | 0.2981 | 2, 4, 6, 8, 10, 12, 14, 15 |
| sigreg | 15 | 0.2366 | 0.3820 | **0.3093** | 0.3093 | 2, 4, 6, 8, 10, 12, 14, 15 |
| svreg | 15 | 0.2618 | 0.4893 | **0.3755** | 0.3755 | 2, 4, 6, 8, 10, 12, 15 |
| noreg | 8 | 0.3736 | 0.3931 | **0.3833** | 0.4370 | 2, 4, 6, 8, 10, 12, 14, 15 |
