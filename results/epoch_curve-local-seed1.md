# Per-epoch val probe curve (seed 1, runs local)

Written by `scripts/epoch_curve.py`. Every row: the encoder saved after that many epochs of the
15-epoch schedule (ConvEncoder_<E-1>.pth; 15 = last.pt), exported in eval mode without input noise, probed
by score.py on **val** (never --test). mean = (linear + kNN) / 2. RankMe pooled and between share from
`analysis/collapse.py` on val. source: the results folder (reused or new).

## pooledvc-s4

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3441 | 0.4145 | 0.2401 | 0.5888 | 0.3793 | 23.99 | 0.1292 | pooledvc-s4-ep2-local |
| 4 | 0.2364 | 0.2944 | 0.0731 | 0.5157 | 0.2654 | 33.44 | 0.1031 | pooledvc-s4-ep4-local |
| 6 | 0.2263 | 0.2665 | 0.0794 | 0.4537 | **0.2464** | 50.02 | 0.1061 | pooledvc-s4-ep6-local |
| 8 | 0.2561 | 0.2525 | 0.1170 | 0.3881 | 0.2543 | 70.75 | 0.0878 | pooledvc-s4-ep8-local |
| 10 | 0.2642 | 0.2905 | 0.1650 | 0.4161 | 0.2773 | 80.62 | 0.0773 | pooledvc-s4-ep10-local |
| 12 | 0.2758 | 0.3139 | 0.1997 | 0.4282 | 0.2949 | 85.93 | 0.0705 | pooledvc-s4-ep12-local |
| 14 | 0.2742 | 0.3176 | 0.2005 | 0.4348 | 0.2959 | 87.10 | 0.0703 | pooledvc-s4-ep14-local |
| 15 | 0.2757 | 0.3184 | 0.2028 | 0.4340 | 0.2971 | 87.27 | 0.0699 | pooledvc-s4-ep15-local |

## vicreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3844 | 0.3708 | 0.2146 | 0.5271 | 0.3776 | 44.19 | 0.0259 | vicreg-ep2-local |
| 4 | 0.3585 | 0.4110 | 0.3417 | 0.4802 | 0.3847 | 54.77 | 0.0156 | vicreg-ep4-local |
| 6 | 0.3024 | 0.2462 | 0.1547 | 0.3376 | 0.2743 | 66.82 | 0.0082 | vicreg-ep6-local |
| 8 | 0.2805 | 0.2067 | 0.1324 | 0.2809 | 0.2436 | 66.88 | 0.0058 | vicreg-ep8-local |
| 10 | 0.2795 | 0.1864 | 0.1185 | 0.2543 | **0.2330** | 62.88 | 0.0052 | vicreg-ep10-local |
| 12 | 0.2833 | 0.1856 | 0.1286 | 0.2427 | 0.2344 | 60.27 | 0.0051 | vicreg-ep12-local |
| 14 | 0.2840 | 0.1889 | 0.1318 | 0.2460 | 0.2364 | 59.30 | 0.0051 | vicreg-ep14-local |
| 15 | 0.2838 | 0.1884 | 0.1323 | 0.2445 | 0.2361 | 59.35 | 0.0051 | vicreg-ep15-local |

## sigreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3598 | 0.7583 | 0.5110 | 1.0056 | 0.5591 | 93.79 | 0.0096 | sigreg-ep2-local |
| 4 | 0.4840 | 0.5908 | 0.6287 | 0.5529 | 0.5374 | 33.96 | 0.0231 | sigreg-ep4-local |
| 6 | 0.4855 | 0.4913 | 0.5029 | 0.4796 | 0.4884 | 20.05 | 0.0241 | sigreg-ep6-local |
| 8 | 0.5285 | 0.5855 | 0.4941 | 0.6770 | 0.5570 | 18.34 | 0.0134 | sigreg-ep8-local |
| 10 | 0.3824 | 0.5369 | 0.2699 | 0.8038 | 0.4597 | 1.82 | 0.5797 | sigreg-ep10-local |
| 12 | 0.3590 | 0.4338 | 0.1661 | 0.7014 | **0.3964** | 1.73 | 0.6420 | sigreg-ep12-local |
| 14 | 0.3550 | 0.4791 | 0.1814 | 0.7768 | 0.4171 | 1.74 | 0.6371 | sigreg-ep14-local |
| 15 | 0.3517 | 0.4742 | 0.1812 | 0.7672 | 0.4130 | 1.74 | 0.6363 | sigreg-ep15-local |

## svreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3985 | 0.5604 | 0.4167 | 0.7041 | 0.4795 | 13.75 | 0.0135 | svreg-ep2-local |
| 4 | 0.3509 | 0.5397 | 0.4046 | 0.6749 | 0.4453 | 11.23 | 0.0219 | svreg-ep4-local |
| 6 | 0.3239 | 0.5148 | 0.4018 | 0.6277 | 0.4194 | 10.80 | 0.0245 | svreg-ep6-local |
| 8 | 0.3120 | 0.5073 | 0.4148 | 0.5999 | 0.4096 | 10.05 | 0.0281 | svreg-ep8-local |
| 10 | 0.3072 | 0.4967 | 0.4160 | 0.5774 | 0.4019 | 9.47 | 0.0313 | svreg-ep10-local |
| 12 | 0.3071 | 0.4923 | 0.4302 | 0.5544 | **0.3997** | 9.09 | 0.0337 | svreg-ep12-local |
| 14 | 0.3073 | 0.4921 | 0.4364 | 0.5477 | 0.3997 | 8.89 | 0.0350 | svreg-ep14-local |
| 15 | 0.3072 | 0.4924 | 0.4368 | 0.5479 | 0.3998 | 8.87 | 0.0351 | svreg-ep15-local |

## noreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3616 | 0.7448 | 0.5300 | 0.9596 | 0.5532 | 90.49 | 0.0099 | noreg-ep2-local |
| 4 | 0.4366 | 0.5274 | 0.5119 | 0.5430 | 0.4820 | 30.23 | 0.0185 | noreg-ep4-local |
| 6 | 0.3733 | 0.4790 | 0.4485 | 0.5094 | 0.4262 | 19.94 | 0.0266 | noreg-ep6-local |
| 8 | 0.3888 | 0.4230 | 0.4609 | 0.3851 | **0.4059** | 23.50 | 0.0056 | noreg-ep8-local |
| 10 | 0.4532 | 0.4220 | 0.4435 | 0.4004 | 0.4376 | 32.11 | 0.0016 | noreg-ep10-local |
| 12 | 0.4734 | 0.4242 | 0.3962 | 0.4522 | 0.4488 | 34.57 | 0.0008 | noreg-ep12-local |
| 14 | 0.4725 | 0.4147 | 0.3811 | 0.4484 | 0.4436 | 39.93 | 0.0006 | noreg-ep14-local |
| 15 | 0.4789 | 0.4216 | 0.3910 | 0.4521 | 0.4502 | 40.35 | 0.0006 | noreg-ep15-local |

## Best epoch by val mean per method

Same rule for every method: the saved epoch with the lowest val mean (bold above).

| method | best epoch | linear | kNN | mean | mean at 15 | epochs evaluated |
|---|---|---|---|---|---|---|
| pooledvc-s4 | 6 | 0.2263 | 0.2665 | **0.2464** | 0.2971 | 2, 4, 6, 8, 10, 12, 14, 15 |
| vicreg | 10 | 0.2795 | 0.1864 | **0.2330** | 0.2361 | 2, 4, 6, 8, 10, 12, 14, 15 |
| sigreg | 12 | 0.3590 | 0.4338 | **0.3964** | 0.4130 | 2, 4, 6, 8, 10, 12, 14, 15 |
| svreg | 12 | 0.3071 | 0.4923 | **0.3997** | 0.3998 | 2, 4, 6, 8, 10, 12, 14, 15 |
| noreg | 8 | 0.3888 | 0.4230 | **0.4059** | 0.4502 | 2, 4, 6, 8, 10, 12, 14, 15 |
