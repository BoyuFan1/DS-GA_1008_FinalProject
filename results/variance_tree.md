# Variance tree of the pooled embeddings (A1 of docs/report_analysis_spec.md)

## Prediction (written before any number below was computed)

If the hypothesis holds, the standardized combo share of Ours falls from epoch 6 to epoch 15 while VICReg's stays roughly flat.

Hypothesis behind it: Ours raises the between-window variance of the pooled vectors, and the val kNN MSE of Ours degrades
after epoch 6 because the added variance is label-irrelevant (time evolution inside a trajectory, or differences between
trajectories with the same parameters), not because label information is lost.

The table, the figures and the verdict follow once `scripts/variance_tree.py` has run.
