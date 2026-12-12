# Slides 任务（给 B）：Dec 12 视频

**目标**：4 分钟视频用的 slides，6 页，今天（Sat 12-12）交。
**图和结果在哪**：分支 `criterion-v0`（不是 setup）
`git fetch origin && git switch criterion-v0`，图在 `results/figures_v2/`，下午 4 点（ET）后齐全。PNG 放 slides，不用自己跑脚本。
**最终用哪几张图由 Fermat 定**，下面是目前的选择，他看完 figures_v2 可能会改。

**命名**：我们的方法统一叫 "Ours (pooled VC)"。slides 里不出现 S1、queue、pooledvc 这些内部名字。

## 逐页

| 页 | 大约时长 | 内容 | 图 |
|---|---|---|---|
| 1 问题和 setup | 40 s | JEPA：encoder f + predictor g，loss = 预测 MSE + 正则 R；评估 = 冻结 f，pool 成 128 维，linear 和 kNN 预测 α、ζ | 不用图，或一张简单的流程图 |
| 2 诊断 | 50 s | law of total variance：token 方差 = 窗口内 + 窗口间。VICReg (ep 8) 99.5% 在窗口内，窗口间只占 0.5%（random init 1.8%，Ours (ep 6) 9.1%） | `results/figures_v2/variance_split_slides.png`<br>备用：图放不下时，把这几个数做成一张小表 |
| 3 我们的方法 | 40 s | 保留 VICReg，在每个 batch 的 pooled 向量上再加 variance + covariance 惩罚 | 下面的公式 |
| 4 Probe 结果 | 40 s | 各方法 α、ζ 的 linear / kNN MSE。亮点：Ours (ep 6) 在 α 上的 kNN 是 0.092，是图中唯一低于 random init（0.145）的方法（其他方法都按各自 val 最佳 epoch，在 0.160 到 0.549 之间） | `results/figures_v2/probe_mse.png` |
| 5 训练曲线 | 40 s | 每个方法按 val 选最佳 epoch（星号）。Ours 在 epoch 6 最好，之后 kNN 变差；VICReg 一直平稳 | `results/figures_v2/epoch_curve_slides.png` |
| 6 Takeaway | 20 s | val：Ours 0.264 vs VICReg 0.271，单 seed 算持平。test（提交的 checkpoint）：linear 0.283，kNN 0.343。下一步：多 seed，训练后期减弱 pooled 项 | 无 |

**删掉**：PCA、spectrum、per-dim std 这些图（报告里再用），S1 和 queue 相关的内容。

## 第 3 页公式（LaTeX）

```latex
\bar z_n = \frac{1}{196}\sum_{p=1}^{196} z_{n,p} \in \mathbb{R}^{128},
\qquad P \in \mathbb{R}^{16\times 128}\ \text{(8 context + 8 target windows)}

\mathcal{L} = \underbrace{\mathrm{MSE} + V_{\text{tok}} + C_{\text{tok}}}_{\text{VICReg baseline}} + c\,R(P), \quad c = 45

R(P) = \frac{1}{128}\sum_{k}\max\!\big(0,\ 1-\sqrt{\mathrm{Var}(P_{:,k})+10^{-4}}\big)
     + \frac{1}{128}\sum_{k\neq l}\mathrm{Cov}(P)_{kl}^{2}
```

## 提交（今天截止，B 负责上传）
1. 视频
2. `3_People.npz`（Fermat 发给你）
3. receipt，原样贴：

```text
receipt 3_People.npz  file f430e55d8ea9  score.py dfd130feadab  F 4  d 128  linear 0.2833  kNN 0.3428
```

Fermat 自己录他那段（诊断、方法、结果数字，约 45 秒），录好发你拼进去。
