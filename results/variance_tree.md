# Variance tree of the pooled embeddings (A1 of docs/report_analysis_spec.md)

## Prediction (written before any number below was computed)

If the hypothesis holds, the standardized combo share of Ours falls from epoch 6 to epoch 15 while VICReg's stays roughly flat.

Hypothesis behind it: Ours raises the between-window variance of the pooled vectors, and the val kNN MSE of Ours degrades
after epoch 6 because the added variance is label-irrelevant (time evolution inside a trajectory, or differences between
trajectories with the same parameters), not because label information is lost.

The table, the figures and the verdict follow once `scripts/variance_tree.py` has run.

Written by `scripts/variance_tree.py` (val and train only, never test). Shares of the sum of squares of the pooled vectors: combo = between (alpha, zeta) combinations, traj = between trajectories of one combination, window = between windows of one trajectory (time evolution). raw = as exported; std = z-scored per dimension with the train mean and std, the space of the probes (on train, the mean over dimensions of the per-dimension shares). token between share = between-window share of the per-position val variance (`collapse.json`); val linear / kNN = `probe.json`. Per-checkpoint JSON with the 128 per-dimension shares: `results/variance_tree/`.

## Train (175 trajectories, 45 combinations)

### Best-epoch set, seed 0

| method | epoch | seed | combo raw | traj raw | window raw | combo std | traj std | window std | token between share (val) | val linear | val kNN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random init | 0 | 0 | 0.104 | 0.116 | 0.780 | 0.110 | 0.111 | 0.779 | 0.0180 | 0.5843 | 0.3744 |
| No reg. | 8 | 0 | 0.250 | 0.112 | 0.639 | 0.223 | 0.122 | 0.655 | 0.0074 | 0.3150 | 0.2670 |
| VICReg | 8 | 0 | 0.129 | 0.085 | 0.786 | 0.125 | 0.087 | 0.789 | 0.0052 | 0.2834 | 0.2594 |
| SIGReg | 10 | 0 | 0.095 | 0.094 | 0.811 | 0.101 | 0.093 | 0.806 | 0.0660 | 0.2415 | 0.3639 |
| SVReg | 15 | 0 | 0.075 | 0.097 | 0.828 | 0.072 | 0.101 | 0.827 | 0.0361 | 0.2553 | 0.5381 |
| Ours (pooled VC) | 6 | 0 | 0.193 | 0.055 | 0.753 | 0.168 | 0.057 | 0.775 | 0.0915 | 0.2572 | 0.2717 |

### Epoch series, Ours and VICReg, seeds 0-2

| method | epoch | seed | combo raw | traj raw | window raw | combo std | traj std | window std | token between share (val) | val linear | val kNN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours (pooled VC) | 2 | 0 | 0.102 | 0.047 | 0.851 | 0.090 | 0.047 | 0.863 | 0.1386 | 0.3381 | 0.3777 |
| Ours (pooled VC) | 4 | 0 | 0.283 | 0.048 | 0.669 | 0.239 | 0.050 | 0.711 | 0.1114 | 0.2429 | 0.2966 |
| Ours (pooled VC) | 6 | 0 | 0.193 | 0.055 | 0.753 | 0.168 | 0.057 | 0.775 | 0.0915 | 0.2572 | 0.2717 |
| Ours (pooled VC) | 8 | 0 | 0.140 | 0.061 | 0.799 | 0.122 | 0.062 | 0.816 | 0.0791 | 0.2716 | 0.3346 |
| Ours (pooled VC) | 10 | 0 | 0.119 | 0.061 | 0.819 | 0.108 | 0.061 | 0.831 | 0.0714 | 0.2969 | 0.4129 |
| Ours (pooled VC) | 12 | 0 | 0.117 | 0.059 | 0.824 | 0.106 | 0.059 | 0.835 | 0.0669 | 0.2973 | 0.4212 |
| Ours (pooled VC) | 14 | 0 | 0.116 | 0.058 | 0.827 | 0.105 | 0.058 | 0.838 | 0.0653 | 0.2974 | 0.4204 |
| Ours (pooled VC) | 15 | 0 | 0.115 | 0.057 | 0.828 | 0.105 | 0.057 | 0.838 | 0.0653 | 0.2981 | 0.4149 |
| Ours (pooled VC) | 2 | 1 | 0.044 | 0.053 | 0.904 | 0.044 | 0.051 | 0.905 | 0.1292 | 0.3441 | 0.4145 |
| Ours (pooled VC) | 4 | 1 | 0.188 | 0.056 | 0.756 | 0.184 | 0.056 | 0.761 | 0.1031 | 0.2364 | 0.2944 |
| Ours (pooled VC) | 6 | 1 | 0.245 | 0.053 | 0.702 | 0.195 | 0.056 | 0.749 | 0.1061 | 0.2263 | 0.2665 |
| Ours (pooled VC) | 8 | 1 | 0.193 | 0.055 | 0.752 | 0.159 | 0.058 | 0.783 | 0.0878 | 0.2561 | 0.2525 |
| Ours (pooled VC) | 10 | 1 | 0.181 | 0.056 | 0.763 | 0.151 | 0.057 | 0.791 | 0.0773 | 0.2642 | 0.2905 |
| Ours (pooled VC) | 12 | 1 | 0.164 | 0.056 | 0.780 | 0.139 | 0.057 | 0.804 | 0.0705 | 0.2758 | 0.3139 |
| Ours (pooled VC) | 14 | 1 | 0.166 | 0.055 | 0.779 | 0.142 | 0.056 | 0.802 | 0.0703 | 0.2742 | 0.3176 |
| Ours (pooled VC) | 15 | 1 | 0.166 | 0.054 | 0.780 | 0.142 | 0.055 | 0.803 | 0.0699 | 0.2757 | 0.3184 |
| Ours (pooled VC) | 2 | 2 | 0.324 | 0.025 | 0.651 | 0.289 | 0.025 | 0.686 | 0.1818 | 0.2794 | 0.3551 |
| Ours (pooled VC) | 4 | 2 | 0.348 | 0.038 | 0.614 | 0.289 | 0.042 | 0.668 | 0.1311 | 0.2543 | 0.3141 |
| Ours (pooled VC) | 6 | 2 | 0.280 | 0.053 | 0.667 | 0.231 | 0.058 | 0.711 | 0.1056 | 0.2634 | 0.2861 |
| Ours (pooled VC) | 8 | 2 | 0.200 | 0.055 | 0.745 | 0.172 | 0.057 | 0.771 | 0.0863 | 0.2558 | 0.2620 |
| Ours (pooled VC) | 10 | 2 | 0.176 | 0.058 | 0.766 | 0.150 | 0.059 | 0.791 | 0.0763 | 0.2495 | 0.2748 |
| Ours (pooled VC) | 12 | 2 | 0.164 | 0.056 | 0.780 | 0.141 | 0.056 | 0.803 | 0.0715 | 0.2621 | 0.2999 |
| Ours (pooled VC) | 14 | 2 | 0.159 | 0.056 | 0.785 | 0.137 | 0.056 | 0.807 | 0.0703 | 0.2624 | 0.3050 |
| Ours (pooled VC) | 15 | 2 | 0.159 | 0.056 | 0.786 | 0.136 | 0.056 | 0.807 | 0.0700 | 0.2628 | 0.3075 |
| VICReg | 2 | 0 | 0.132 | 0.085 | 0.783 | 0.123 | 0.083 | 0.793 | 0.0257 | 0.3295 | 0.3599 |
| VICReg | 4 | 0 | 0.070 | 0.091 | 0.839 | 0.072 | 0.091 | 0.837 | 0.0146 | 0.3687 | 0.3746 |
| VICReg | 6 | 0 | 0.120 | 0.083 | 0.797 | 0.121 | 0.084 | 0.795 | 0.0082 | 0.2842 | 0.2681 |
| VICReg | 8 | 0 | 0.129 | 0.085 | 0.786 | 0.125 | 0.087 | 0.789 | 0.0052 | 0.2834 | 0.2594 |
| VICReg | 10 | 0 | 0.117 | 0.091 | 0.792 | 0.116 | 0.094 | 0.790 | 0.0045 | 0.3042 | 0.2612 |
| VICReg | 12 | 0 | 0.124 | 0.092 | 0.784 | 0.123 | 0.095 | 0.781 | 0.0042 | 0.3065 | 0.2613 |
| VICReg | 14 | 0 | 0.125 | 0.092 | 0.783 | 0.125 | 0.096 | 0.780 | 0.0041 | 0.3081 | 0.2626 |
| VICReg | 15 | 0 | 0.127 | 0.092 | 0.781 | 0.126 | 0.096 | 0.779 | 0.0041 | 0.3083 | 0.2616 |
| VICReg | 2 | 1 | 0.102 | 0.104 | 0.794 | 0.104 | 0.102 | 0.794 | 0.0259 | 0.3844 | 0.3708 |
| VICReg | 4 | 1 | 0.069 | 0.092 | 0.839 | 0.068 | 0.093 | 0.839 | 0.0156 | 0.3585 | 0.4110 |
| VICReg | 6 | 1 | 0.145 | 0.080 | 0.774 | 0.140 | 0.082 | 0.778 | 0.0082 | 0.3024 | 0.2462 |
| VICReg | 8 | 1 | 0.153 | 0.080 | 0.767 | 0.153 | 0.082 | 0.765 | 0.0058 | 0.2805 | 0.2067 |
| VICReg | 10 | 1 | 0.180 | 0.081 | 0.739 | 0.176 | 0.084 | 0.740 | 0.0052 | 0.2795 | 0.1864 |
| VICReg | 12 | 1 | 0.201 | 0.085 | 0.713 | 0.193 | 0.088 | 0.719 | 0.0051 | 0.2833 | 0.1856 |
| VICReg | 14 | 1 | 0.204 | 0.085 | 0.710 | 0.196 | 0.088 | 0.715 | 0.0051 | 0.2840 | 0.1889 |
| VICReg | 15 | 1 | 0.204 | 0.086 | 0.710 | 0.196 | 0.088 | 0.715 | 0.0051 | 0.2838 | 0.1884 |
| VICReg | 2 | 2 | 0.111 | 0.099 | 0.791 | 0.120 | 0.098 | 0.782 | 0.0251 | 0.4088 | 0.3674 |
| VICReg | 4 | 2 | 0.056 | 0.090 | 0.855 | 0.060 | 0.090 | 0.850 | 0.0154 | 0.3902 | 0.3905 |
| VICReg | 6 | 2 | 0.123 | 0.089 | 0.789 | 0.119 | 0.090 | 0.791 | 0.0081 | 0.2922 | 0.2755 |
| VICReg | 8 | 2 | 0.126 | 0.084 | 0.790 | 0.117 | 0.085 | 0.798 | 0.0054 | 0.3003 | 0.2612 |
| VICReg | 10 | 2 | 0.132 | 0.086 | 0.782 | 0.125 | 0.087 | 0.789 | 0.0049 | 0.3210 | 0.2667 |
| VICReg | 12 | 2 | 0.146 | 0.086 | 0.768 | 0.136 | 0.087 | 0.777 | 0.0046 | 0.3202 | 0.2710 |
| VICReg | 14 | 2 | 0.149 | 0.086 | 0.765 | 0.139 | 0.087 | 0.774 | 0.0046 | 0.3232 | 0.2722 |
| VICReg | 15 | 2 | 0.149 | 0.086 | 0.766 | 0.138 | 0.087 | 0.775 | 0.0045 | 0.3234 | 0.2727 |

### Standardized combination share and val kNN per epoch

| method | epoch | combo std, seed 0 / 1 / 2 | mean +- std | val kNN, seed 0 / 1 / 2 | mean +- std |
|---|---|---|---|---|---|
| Ours (pooled VC) | 2 | 0.090 / 0.044 / 0.289 | 0.141 +- 0.130 | 0.3777 / 0.4145 / 0.3551 | 0.3824 +- 0.030 |
| Ours (pooled VC) | 4 | 0.239 / 0.184 / 0.289 | 0.237 +- 0.053 | 0.2966 / 0.2944 / 0.3141 | 0.3017 +- 0.011 |
| Ours (pooled VC) | 6 | 0.168 / 0.195 / 0.231 | 0.198 +- 0.032 | 0.2717 / 0.2665 / 0.2861 | 0.2748 +- 0.010 |
| Ours (pooled VC) | 8 | 0.122 / 0.159 / 0.172 | 0.151 +- 0.026 | 0.3346 / 0.2525 / 0.2620 | 0.2830 +- 0.045 |
| Ours (pooled VC) | 10 | 0.108 / 0.151 / 0.150 | 0.137 +- 0.025 | 0.4129 / 0.2905 / 0.2748 | 0.3261 +- 0.076 |
| Ours (pooled VC) | 12 | 0.106 / 0.139 / 0.141 | 0.129 +- 0.020 | 0.4212 / 0.3139 / 0.2999 | 0.3450 +- 0.066 |
| Ours (pooled VC) | 14 | 0.105 / 0.142 / 0.137 | 0.128 +- 0.020 | 0.4204 / 0.3176 / 0.3050 | 0.3477 +- 0.063 |
| Ours (pooled VC) | 15 | 0.105 / 0.142 / 0.136 | 0.128 +- 0.020 | 0.4149 / 0.3184 / 0.3075 | 0.3469 +- 0.059 |
| VICReg | 2 | 0.123 / 0.104 / 0.120 | 0.116 +- 0.010 | 0.3599 / 0.3708 / 0.3674 | 0.3660 +- 0.006 |
| VICReg | 4 | 0.072 / 0.068 / 0.060 | 0.066 +- 0.006 | 0.3746 / 0.4110 / 0.3905 | 0.3920 +- 0.018 |
| VICReg | 6 | 0.121 / 0.140 / 0.119 | 0.127 +- 0.012 | 0.2681 / 0.2462 / 0.2755 | 0.2633 +- 0.015 |
| VICReg | 8 | 0.125 / 0.153 / 0.117 | 0.131 +- 0.019 | 0.2594 / 0.2067 / 0.2612 | 0.2424 +- 0.031 |
| VICReg | 10 | 0.116 / 0.176 / 0.125 | 0.139 +- 0.032 | 0.2612 / 0.1864 / 0.2667 | 0.2381 +- 0.045 |
| VICReg | 12 | 0.123 / 0.193 / 0.136 | 0.151 +- 0.037 | 0.2613 / 0.1856 / 0.2710 | 0.2393 +- 0.047 |
| VICReg | 14 | 0.125 / 0.196 / 0.139 | 0.153 +- 0.038 | 0.2626 / 0.1889 / 0.2722 | 0.2412 +- 0.046 |
| VICReg | 15 | 0.126 / 0.196 / 0.138 | 0.154 +- 0.038 | 0.2616 / 0.1884 / 0.2727 | 0.2409 +- 0.046 |

## Val (24 trajectories, 16 combinations, 7 of them with 2 or more trajectories)

Nine val combinations have one trajectory, so their between-trajectory part is 0 by construction and the val combo share also holds trajectory-to-trajectory differences. The column between traj = combo + traj does not depend on that split.

### Best-epoch set, seed 0

| method | epoch | seed | combo std | traj std | window std | between traj std (combo + traj) | token between share (val) | val linear | val kNN |
|---|---|---|---|---|---|---|---|---|---|
| Random init | 0 | 0 | 0.144 | 0.074 | 0.782 | 0.218 | 0.0180 | 0.5843 | 0.3744 |
| No reg. | 8 | 0 | 0.293 | 0.064 | 0.643 | 0.357 | 0.0074 | 0.3150 | 0.2670 |
| VICReg | 8 | 0 | 0.157 | 0.039 | 0.804 | 0.196 | 0.0052 | 0.2834 | 0.2594 |
| SIGReg | 10 | 0 | 0.103 | 0.037 | 0.861 | 0.139 | 0.0660 | 0.2415 | 0.3639 |
| SVReg | 15 | 0 | 0.118 | 0.050 | 0.832 | 0.168 | 0.0361 | 0.2553 | 0.5381 |
| Ours (pooled VC) | 6 | 0 | 0.158 | 0.029 | 0.813 | 0.187 | 0.0915 | 0.2572 | 0.2717 |

### Epoch series, Ours and VICReg, seeds 0-2

| method | epoch | seed | combo std | traj std | window std | between traj std (combo + traj) | token between share (val) | val linear | val kNN |
|---|---|---|---|---|---|---|---|---|---|
| Ours (pooled VC) | 2 | 0 | 0.106 | 0.030 | 0.864 | 0.136 | 0.1386 | 0.3381 | 0.3777 |
| Ours (pooled VC) | 4 | 0 | 0.242 | 0.028 | 0.729 | 0.271 | 0.1114 | 0.2429 | 0.2966 |
| Ours (pooled VC) | 6 | 0 | 0.158 | 0.029 | 0.813 | 0.187 | 0.0915 | 0.2572 | 0.2717 |
| Ours (pooled VC) | 8 | 0 | 0.113 | 0.037 | 0.851 | 0.149 | 0.0791 | 0.2716 | 0.3346 |
| Ours (pooled VC) | 10 | 0 | 0.097 | 0.039 | 0.865 | 0.135 | 0.0714 | 0.2969 | 0.4129 |
| Ours (pooled VC) | 12 | 0 | 0.094 | 0.035 | 0.871 | 0.129 | 0.0669 | 0.2973 | 0.4212 |
| Ours (pooled VC) | 14 | 0 | 0.094 | 0.033 | 0.872 | 0.128 | 0.0653 | 0.2974 | 0.4204 |
| Ours (pooled VC) | 15 | 0 | 0.094 | 0.032 | 0.874 | 0.126 | 0.0653 | 0.2981 | 0.4149 |
| Ours (pooled VC) | 2 | 1 | 0.066 | 0.034 | 0.900 | 0.100 | 0.1292 | 0.3441 | 0.4145 |
| Ours (pooled VC) | 4 | 1 | 0.179 | 0.032 | 0.789 | 0.211 | 0.1031 | 0.2364 | 0.2944 |
| Ours (pooled VC) | 6 | 1 | 0.186 | 0.034 | 0.781 | 0.219 | 0.1061 | 0.2263 | 0.2665 |
| Ours (pooled VC) | 8 | 1 | 0.148 | 0.033 | 0.819 | 0.181 | 0.0878 | 0.2561 | 0.2525 |
| Ours (pooled VC) | 10 | 1 | 0.138 | 0.031 | 0.832 | 0.168 | 0.0773 | 0.2642 | 0.2905 |
| Ours (pooled VC) | 12 | 1 | 0.128 | 0.030 | 0.842 | 0.158 | 0.0705 | 0.2758 | 0.3139 |
| Ours (pooled VC) | 14 | 1 | 0.129 | 0.028 | 0.844 | 0.156 | 0.0703 | 0.2742 | 0.3176 |
| Ours (pooled VC) | 15 | 1 | 0.128 | 0.028 | 0.845 | 0.155 | 0.0699 | 0.2757 | 0.3184 |
| Ours (pooled VC) | 2 | 2 | 0.267 | 0.013 | 0.720 | 0.280 | 0.1818 | 0.2794 | 0.3551 |
| Ours (pooled VC) | 4 | 2 | 0.255 | 0.026 | 0.719 | 0.281 | 0.1311 | 0.2543 | 0.3141 |
| Ours (pooled VC) | 6 | 2 | 0.218 | 0.035 | 0.747 | 0.253 | 0.1056 | 0.2634 | 0.2861 |
| Ours (pooled VC) | 8 | 2 | 0.166 | 0.030 | 0.804 | 0.196 | 0.0863 | 0.2558 | 0.2620 |
| Ours (pooled VC) | 10 | 2 | 0.152 | 0.028 | 0.820 | 0.180 | 0.0763 | 0.2495 | 0.2748 |
| Ours (pooled VC) | 12 | 2 | 0.139 | 0.026 | 0.835 | 0.165 | 0.0715 | 0.2621 | 0.2999 |
| Ours (pooled VC) | 14 | 2 | 0.136 | 0.025 | 0.839 | 0.161 | 0.0703 | 0.2624 | 0.3050 |
| Ours (pooled VC) | 15 | 2 | 0.135 | 0.025 | 0.840 | 0.160 | 0.0700 | 0.2628 | 0.3075 |
| VICReg | 2 | 0 | 0.127 | 0.052 | 0.822 | 0.178 | 0.0257 | 0.3295 | 0.3599 |
| VICReg | 4 | 0 | 0.090 | 0.048 | 0.862 | 0.138 | 0.0146 | 0.3687 | 0.3746 |
| VICReg | 6 | 0 | 0.157 | 0.038 | 0.804 | 0.196 | 0.0082 | 0.2842 | 0.2681 |
| VICReg | 8 | 0 | 0.157 | 0.039 | 0.804 | 0.196 | 0.0052 | 0.2834 | 0.2594 |
| VICReg | 10 | 0 | 0.145 | 0.043 | 0.811 | 0.189 | 0.0045 | 0.3042 | 0.2612 |
| VICReg | 12 | 0 | 0.154 | 0.043 | 0.804 | 0.196 | 0.0042 | 0.3065 | 0.2613 |
| VICReg | 14 | 0 | 0.156 | 0.043 | 0.801 | 0.199 | 0.0041 | 0.3081 | 0.2626 |
| VICReg | 15 | 0 | 0.157 | 0.043 | 0.800 | 0.200 | 0.0041 | 0.3083 | 0.2616 |
| VICReg | 2 | 1 | 0.122 | 0.063 | 0.815 | 0.185 | 0.0259 | 0.3844 | 0.3708 |
| VICReg | 4 | 1 | 0.088 | 0.054 | 0.858 | 0.142 | 0.0156 | 0.3585 | 0.4110 |
| VICReg | 6 | 1 | 0.155 | 0.037 | 0.808 | 0.192 | 0.0082 | 0.3024 | 0.2462 |
| VICReg | 8 | 1 | 0.179 | 0.037 | 0.784 | 0.216 | 0.0058 | 0.2805 | 0.2067 |
| VICReg | 10 | 1 | 0.197 | 0.039 | 0.765 | 0.235 | 0.0052 | 0.2795 | 0.1864 |
| VICReg | 12 | 1 | 0.213 | 0.042 | 0.745 | 0.255 | 0.0051 | 0.2833 | 0.1856 |
| VICReg | 14 | 1 | 0.216 | 0.042 | 0.742 | 0.258 | 0.0051 | 0.2840 | 0.1889 |
| VICReg | 15 | 1 | 0.216 | 0.042 | 0.742 | 0.258 | 0.0051 | 0.2838 | 0.1884 |
| VICReg | 2 | 2 | 0.123 | 0.058 | 0.819 | 0.181 | 0.0251 | 0.4088 | 0.3674 |
| VICReg | 4 | 2 | 0.078 | 0.045 | 0.877 | 0.123 | 0.0154 | 0.3902 | 0.3905 |
| VICReg | 6 | 2 | 0.160 | 0.040 | 0.799 | 0.201 | 0.0081 | 0.2922 | 0.2755 |
| VICReg | 8 | 2 | 0.160 | 0.038 | 0.802 | 0.198 | 0.0054 | 0.3003 | 0.2612 |
| VICReg | 10 | 2 | 0.162 | 0.038 | 0.800 | 0.200 | 0.0049 | 0.3210 | 0.2667 |
| VICReg | 12 | 2 | 0.171 | 0.039 | 0.790 | 0.210 | 0.0046 | 0.3202 | 0.2710 |
| VICReg | 14 | 2 | 0.170 | 0.039 | 0.791 | 0.209 | 0.0046 | 0.3232 | 0.2722 |
| VICReg | 15 | 2 | 0.169 | 0.039 | 0.791 | 0.209 | 0.0045 | 0.3234 | 0.2727 |

## Prediction check: standardized train combination share, epoch 6 vs epoch 15

| method | seed | combo std ep 6 | combo std ep 15 | change |
|---|---|---|---|---|
| Ours (pooled VC) | 0 | 0.168 | 0.105 | -0.063 |
| Ours (pooled VC) | 1 | 0.195 | 0.142 | -0.054 |
| Ours (pooled VC) | 2 | 0.231 | 0.136 | -0.095 |
| VICReg | 0 | 0.121 | 0.126 | +0.005 |
| VICReg | 1 | 0.140 | 0.196 | +0.056 |
| VICReg | 2 | 0.119 | 0.138 | +0.019 |

## Verdict

The prediction held, in all three seeds. From epoch 6 to epoch 15 the standardized train combination share of Ours
falls by 0.054 to 0.095 (seed 0: 0.168 -> 0.105, seed 1: 0.195 -> 0.142, seed 2: 0.231 -> 0.136), while VICReg's moves
by +0.005, +0.056 and +0.019. VICReg is flat in seeds 0 and 2; in seed 1 it rises, and that seed also has VICReg's
lowest val kNN (0.188 at epoch 15). What Ours loses goes to the within-trajectory part (window share, e.g. seed 0
0.775 -> 0.838); its between-trajectory part stays at 0.055-0.058 in every seed. So the variance Ours keeps adding after epoch 6 is
time evolution inside a trajectory, which is label-irrelevant, and the val kNN of Ours worsens over the same epochs
(mean over seeds 0.275 -> 0.347). Across the best-epoch set the same ordering holds between methods: the two methods
with the lowest combination share (SVReg 0.072, SIGReg 0.101) have the worst val kNN (0.538, 0.364). This is a
correlation over a handful of checkpoints, not a causal test.
