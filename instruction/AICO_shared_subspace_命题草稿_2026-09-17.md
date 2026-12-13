# AICO shared-subspace 第一组命题草稿

版本：2026-09-17

说明：本文档是 shared-subspace 主线的第一版命题草稿，用于统一理论叙述与后续实验设计。下面的命题分为两类：

- `可直接作为推导目标的命题候选`：后续应尝试正式证明；
- `当前实验已支持但尚未完成证明的工作假设`：可作为研究动机和推导方向，但不能直接写成定理。

本文档不覆盖现有 `routing / abstention` 理论线；这里只处理“历史信息量 -> 结构估计误差 -> 新任务查询成本”的 shared-subspace 主线。

## 1. 目标

我们希望回答一个比“结构方法是否有效”更具体的问题：

> 在共享低维结构存在、但需要用有限历史函数值去学习它时，历史观测量如何决定子空间估计误差，而该误差又如何决定新任务达到给定精度所需的查询成本？

这条链至少需要拆成三层对象：

1. 历史观测量与观测协议；
2. 子空间估计误差；
3. 在给定估计误差下的新任务优化复杂度。

## 2. 统一模型与记号

令目标任务族满足

\[
f_\tau(x)=g_\tau(U_*^\top x)+r_\tau(x), \qquad x \in \mathbb B_2(R)\subset \mathbb R^d,
\]

其中：

- `U_* in R^{d x k}` 为真实共享子空间，`U_*^T U_* = I_k`，且 `k << d`；
- `g_tau` 为任务特有低维目标；
- `r_tau` 为偏离共享结构的残差项；
- 观测接口为函数值 `y = f_tau(x) + xi`。

历史数据来自 `M` 个任务，每个任务在 `P` 个 probe 点进行观测。记总历史 probe 数为

\[
N_{\mathrm{hist}} = M P,
\]

若每次 probe 通过坐标有限差分构造梯度代理，则总历史查询成本约为

\[
Q_{\mathrm{hist}} \asymp (2d+1) N_{\mathrm{hist}}.
\]

记估计子空间为 `hat U`，其投影误差为

\[
\eta = \|\hat U \hat U^\top - U_* U_*^\top\|_{\mathrm{op}}.
\]

记优化器侧的协议平台项为

\[
\varepsilon_{\mathrm{opt}}(B, R, \text{anchor}, \text{fd\_eps}),
\]

它用于吸收有限预算、锚点限制、搜索半径和有限差分精度造成的非结构误差底。

## 3. 第一组命题候选

### 命题候选 A：已知真实子空间时的维度分离

在 `r_tau = 0`、`g_tau` 在低维域内满足适当光滑性与曲率条件时，若真实子空间 `U_*` 已知，则目标任务达到精度 `eps` 所需的查询成本应主要依赖 `k` 而非 `d`；相对地，从原空间直接进行无历史零阶搜索的成本主导项应依赖 `d`。

更具体地，第一版希望得到如下形式的结论：

\[
Q_{\mathrm{oracle}}(\varepsilon) \lesssim C_g \, k \, \Psi(\varepsilon),
\qquad
Q_{\mathrm{scratch}}(\varepsilon) \gtrsim c_g \, d \, \Psi(\varepsilon),
\]

其中 `Psi(eps)` 表示由光滑性、条件数与目标精度共同决定的项。

这一定理的作用不是宣称“任何结构方法都优于任何高维方法”，而是给出：

- 一个清楚的 oracle 参照；
- 一个后续定义“学习结构是否值得”的复杂度基准。

### 命题候选 B：历史观测量到子空间误差

在历史任务提供足够多样信号、且 probe 设计满足基本覆盖条件时，估计误差 `eta` 应随总历史信息量下降。

第一版更现实的目标不是追求最优常数，而是先得到一种可解释的上界结构，例如

\[
\eta \lesssim
\frac{1}{\gamma}
\left(
\sqrt{\frac{k + \log d}{N_{\mathrm{hist}}}}
+ \sigma_{\mathrm{hist}}
+ \rho_{\mathrm{misspec}}
\right),
\]

其中：

- `gamma` 表示结构信号的有效谱间隔或可识别强度；
- `sigma_hist` 表示历史观测扰动强度；
- `rho_misspec` 表示历史任务相对共享模型的失配程度。

这里最关键的不是具体幂次，而是把三种来源分开：

1. 信息不足；
2. 观测噪声；
3. 结构失配。

### 命题候选 C：子空间误差到目标任务查询成本

若优化只在 `hat U` 张成的子空间中进行，则新任务误差不应仅由 `eta` 决定，还应显式包含协议平台项 `eps_opt` 与残差项 `rho`。

第一版希望得到的命题形态是：

\[
R_B(\hat U)
\le
C_1 \, \eta
+ C_2 \, \rho
+ C_3 \, \varepsilon_{\mathrm{opt}}(B, R, \text{anchor}, \text{fd\_eps}),
\]

或者等价地，对达到目标精度 `eps` 的查询成本写成：

\[
Q_{\mathrm{target}}(\varepsilon; \hat U)
\le
Q_{\mathrm{oracle}}(\varepsilon - C_1 \eta - C_2 \rho - C_3 \varepsilon_{\mathrm{opt}}).
\]

这个命题直接对应当前实验中的三个现象：

1. `eta` 变差时，estimated-subspace 表现会逐步退化；
2. `~0.006` 平台不能只归咎于 `eta`；
3. 当 `eps` 低于平台项时，结构方法也会出现误差底。

### 命题候选 D：摊销阈值

若我们把历史采集成本和 `N` 个后续新任务成本放在同一账本下，那么结构学习值得投入的条件可写成一个明确的 break-even 不等式。

记

\[
Q_{\mathrm{transfer}}(\varepsilon; \eta)
\]

为使用估计子空间时单个新任务达到精度 `eps` 的平均成本，则总成本满足

\[
Q_{\mathrm{total}}(N)
=
Q_{\mathrm{hist}}
+ N \cdot Q_{\mathrm{transfer}}(\varepsilon; \eta).
\]

相对于每个任务都从零求解，

\[
Q_{\mathrm{total}}(N)
<
N \cdot Q_{\mathrm{scratch}}(\varepsilon)
\]

的充要条件是

\[
N >
\frac{Q_{\mathrm{hist}}}
{Q_{\mathrm{scratch}}(\varepsilon) - Q_{\mathrm{transfer}}(\varepsilon; \eta)}.
\]

这条结论本身代数上并不难，但它是把理论与实验真正接起来的关键，因为它说明：

- 结构学习是否值得，并不由单任务 regret 单独决定；
- 它由历史投入、估计误差和下游任务数量共同决定。

## 4. 当前实验对上述命题的支持边界

### 已有证据较强支持的部分

1. `命题候选 A` 的现象层版本已经较强：在 repaired `strict v4` 的高维实验中，`estimated_subspace` 与原空间无历史方法之间存在稳定 gap。
2. `命题候选 C` 的“平台项不可忽略”已有直接实验证据：`platform ablation` 表明锚点和搜索半径会显著改变误差底。
3. `命题候选 D` 的会计框架已经在现有摊销统计中出现，虽然还没有被组织成明确命题。

### 目前仍只能作为工作假设的部分

1. `命题候选 B` 还缺一组干净的“历史信息量 -> eta -> target cost”前沿实验。
2. 带噪结果目前是在历史梯度估计层面加噪，只能支持结构估计敏感性，不能直接支持 noisy-query complexity。
3. `mismatch + noise` 仍基于旧 `v2` 风格流程，只能作为辅助鲁棒性证据。

## 5. 立即应跑的实验

### 实验 E1：strict-v4 步长上限公平性复核

目的：

- 把随机方向步长搜索从 `1.6` 明确扩到 `3.2`；
- 复核当前 repaired canonical numbers 是否还会继续收缩。

最小有价值版本：

- `d = 256`
- `k = 3`
- 采用 repaired `strict v4 large` 或 `xlarge k=3` 的其余协议
- 只重跑严格需要的高维设置，不重复整套大扫描。

该实验若确认 `3.2` 仍显著改进，则后续文档必须把 `1.6` 版本降级为“过渡 canonical numbers”。

### 实验 E2：历史信息量前沿

目的：

- 直接测量 `Q_hist`、`eta` 与新任务 regret / success@threshold` 的关系；
- 为 `命题候选 B + C + D` 提供同一协议下的证据链。

建议最小网格：

- `d in {64, 256}`
- `history_tasks in {2, 4, 8, 12}`
- `probe_points in {1, 2, 4}`
- 其余协议与 strict `v4` 对齐。

核心输出：

1. `history_query_cost_mean`
2. `projector_error_mean`
3. `estimated_subspace` 的 regret 与 success@threshold
4. 与 `oracle_subspace`、`scratch_random_direction` 的对照

### 暂时不优先的实验

1. 更大规模的 `mismatch + noise` 扫描：当前协议不统一，继续扩大会先放大口径问题。
2. 更多 `platform ablation` 维度：已经足够支持“平台不全是结构误差”这一点。
3. 更大规模同类 xlarge 扫描：目前边际价值低于信息量前沿和 `3.2` 公平性复核。

## 6. 下一步写作顺序

最合理的推进顺序是：

1. 先用 `命题候选 A` 给出 oracle / scratch / estimated 三层对象；
2. 再用 `命题候选 B` 写历史观测如何进入 `eta`；
3. 用 `命题候选 C` 明确平台项与结构误差是两类不同对象；
4. 最后用 `命题候选 D` 把实验中的摊销图和理论会计统一起来。

如果这四步能打通，shared-subspace 主线就不再只是“实验上看起来有效”，而是进入“已有清晰理论问题、变量分解和证明目标”的状态。
