# Per-epoch val probe curve (seed 0)

Written by `scripts/epoch_curve.py`. Every row: the encoder saved after that many epochs of the
15-epoch schedule (ConvEncoder_<E-1>.pth; 15 = last.pt), exported in eval mode without input noise, probed
by score.py on **val** (never --test). mean = (linear + kNN) / 2. RankMe pooled and between share from
`analysis/collapse.py` on val. source: the results folder (reused or new). pooledvc-s4 epochs 2-6 come
from its 6-epoch screening run, which the promotion resumed on the same schedule.

## pooledvc-s4

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3381 | 0.3777 | 0.1772 | 0.5783 | 0.3579 | 24.34 | 0.1386 | pooledvc-s4-ep2 |
| 4 | 0.2429 | 0.2966 | 0.0686 | 0.5245 | 0.2697 | 32.33 | 0.1114 | pooledvc-s4-ep4 |
| 6 | 0.2572 | 0.2717 | 0.0918 | 0.4516 | **0.2644** | 56.89 | 0.0915 | pooledvc-s4-ep6 |
| 8 | 0.2716 | 0.3346 | 0.2056 | 0.4637 | 0.3031 | 74.26 | 0.0791 | pooledvc-s4-ep8 |
| 10 | 0.2969 | 0.4129 | 0.3661 | 0.4598 | 0.3549 | 82.73 | 0.0714 | pooledvc-s4-ep10 |
| 12 | 0.2973 | 0.4212 | 0.3487 | 0.4938 | 0.3593 | 87.51 | 0.0669 | pooledvc-s4-ep12 |
| 14 | 0.2974 | 0.4204 | 0.3774 | 0.4634 | 0.3589 | 89.04 | 0.0653 | pooledvc-s4-ep14 |
| 15 | 0.2981 | 0.4149 | 0.3433 | 0.4864 | 0.3565 | 89.18 | 0.0653 | pooledvc-s4 |

## vicreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3295 | 0.3599 | 0.1720 | 0.5478 | 0.3447 | 44.05 | 0.0257 | vicreg-ep2 |
| 4 | 0.3687 | 0.3746 | 0.2823 | 0.4669 | 0.3717 | 55.67 | 0.0146 | vicreg-ep4 |
| 6 | 0.2842 | 0.2681 | 0.1866 | 0.3496 | 0.2762 | 64.67 | 0.0082 | vicreg-ep6 |
| 8 | 0.2834 | 0.2594 | 0.1602 | 0.3587 | **0.2714** | 67.62 | 0.0052 | vicreg-ep8 |
| 10 | 0.3042 | 0.2612 | 0.1668 | 0.3555 | 0.2827 | 64.68 | 0.0045 | vicreg-ep10 |
| 12 | 0.3065 | 0.2613 | 0.1701 | 0.3524 | 0.2839 | 62.72 | 0.0042 | vicreg-ep12 |
| 14 | 0.3081 | 0.2626 | 0.1752 | 0.3500 | 0.2853 | 61.93 | 0.0041 | vicreg-ep14 |
| 15 | 0.3083 | 0.2616 | 0.1747 | 0.3486 | 0.2850 | 61.88 | 0.0041 | vicreg |

## pooledvc-s1

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3915 | 0.3281 | 0.2072 | 0.4491 | 0.3598 | 21.68 | 0.0625 | pooledvc-s1-ep2 |
| 4 | 0.3713 | 0.4105 | 0.3944 | 0.4266 | 0.3909 | 25.71 | 0.0820 | pooledvc-s1-ep4 |
| 6 | 0.3012 | 0.3520 | 0.2171 | 0.4868 | **0.3266** | 22.93 | 0.1057 | pooledvc-s1-ep6 |
| 8 | 0.3678 | 0.3349 | 0.1781 | 0.4917 | 0.3513 | 32.53 | 0.0625 | pooledvc-s1-ep8 |

## sigreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3794 | 0.6607 | 0.3404 | 0.9811 | 0.5201 | 61.78 | 0.0268 | sigreg-ep2 |
| 4 | 0.3336 | 0.4867 | 0.4607 | 0.5128 | 0.4102 | 4.44 | 0.0598 | sigreg-ep4 |
| 6 | 0.3053 | 0.4274 | 0.3202 | 0.5345 | 0.3664 | 2.41 | 0.0626 | sigreg-ep6 |
| 8 | 0.2580 | 0.4048 | 0.2839 | 0.5257 | 0.3314 | 2.33 | 0.0513 | sigreg-ep8 |
| 10 | 0.2415 | 0.3639 | 0.2748 | 0.4530 | **0.3027** | 2.11 | 0.0660 | sigreg-ep10 |
| 12 | 0.2426 | 0.3765 | 0.3171 | 0.4360 | 0.3095 | 1.99 | 0.0753 | sigreg-ep12 |
| 14 | 0.2429 | 0.3776 | 0.3158 | 0.4394 | 0.3103 | 1.93 | 0.0797 | sigreg-ep14 |
| 15 | 0.2433 | 0.3841 | 0.3228 | 0.4453 | 0.3137 | 1.92 | 0.0797 | sigreg |

## svreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.3750 | 0.5959 | 0.4459 | 0.7458 | 0.4854 | 12.43 | 0.0160 | svreg-ep2 |
| 4 | 0.3425 | 0.5479 | 0.4717 | 0.6242 | 0.4452 | 9.79 | 0.0269 | svreg-ep4 |
| 6 | 0.2892 | 0.5456 | 0.5005 | 0.5907 | 0.4174 | 9.49 | 0.0291 | svreg-ep6 |
| 8 | 0.2603 | 0.5441 | 0.5173 | 0.5708 | 0.4022 | 9.12 | 0.0304 | svreg-ep8 |
| 10 | 0.2552 | 0.5452 | 0.5419 | 0.5485 | 0.4002 | 8.72 | 0.0328 | svreg-ep10 |
| 12 | 0.2550 | 0.5386 | 0.5534 | 0.5239 | 0.3968 | 8.36 | 0.0350 | svreg-ep12 |
| 14 | 0.2554 | 0.5381 | 0.5499 | 0.5262 | 0.3968 | 8.21 | 0.0360 | svreg-ep14 |
| 15 | 0.2553 | 0.5381 | 0.5492 | 0.5270 | **0.3967** | 8.20 | 0.0361 | svreg |

## noreg

| epoch | linear | kNN | kNN α | kNN ζ | mean | RankMe pooled | between share | source |
|---|---|---|---|---|---|---|---|---|
| 6 | 0.3194 | 0.3455 | 0.3881 | 0.3029 | **0.3325** | 19.82 | 0.0198 | noreg-ep6 |
| 15 | 0.3732 | 0.3072 | 0.2678 | 0.3466 | 0.3402 | 54.57 | 0.0007 | noreg |

## Best epoch by val mean per method

Same rule for every method: the saved epoch with the lowest val mean (bold above).

| method | best epoch | linear | kNN | mean | mean at 15 | epochs evaluated |
|---|---|---|---|---|---|---|
| pooledvc-s4 | 6 | 0.2572 | 0.2717 | **0.2644** | 0.3565 | 2, 4, 6, 8, 10, 12, 14, 15 |
| vicreg | 8 | 0.2834 | 0.2594 | **0.2714** | 0.2850 | 2, 4, 6, 8, 10, 12, 14, 15 |
| pooledvc-s1 | 6 | 0.3012 | 0.3520 | **0.3266** | - | 2, 4, 6, 8 |
| sigreg | 10 | 0.2415 | 0.3639 | **0.3027** | 0.3137 | 2, 4, 6, 8, 10, 12, 14, 15 |
| svreg | 15 | 0.2553 | 0.5381 | **0.3967** | 0.3967 | 2, 4, 6, 8, 10, 12, 14, 15 |
| noreg | 6 | 0.3194 | 0.3455 | **0.3325** | 0.3402 | 6, 15 |
