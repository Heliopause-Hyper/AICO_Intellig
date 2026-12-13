# 结构研究数据审计

从仓库根目录运行。只用 Python 3.9+ 标准库，不启动仿真、训练或联网。源数据只读，输出写入新的目录，已存在的目录不会覆盖。

```bash
python3 -m scripts.experiments.structure_study.audit_data
```

默认输出在 `results/structure_study/audit_年月日_时分秒/`。带回 Mac 时只需 `summary.md` 和 `audit.json`。它们不包含原始输入输出、实例 ID 列表或模型。仓库默认忽略这一结果目录。

## 范围

- 默认使用 `results/curated_datasets/universes/training/experiment_paths.txt`。先核对报告中的清单日期。每个实验优先读取 manifest 的 canonical_paths，防止合并表和分片重复计算。没有 manifest 时只读取指定目录下的 shard_* 或目录本身。无 run_summary 的轻量视图单列。
- 已知质量排除清单 `training/experiment_quality_exclusions.json` 对所有来源生效。未登记的新增实验需显式指定单个实验目录，可重复传入 --extra。补充批次独立统计，不能直接与 training 相加。若路径是包含多个不同实验的父目录，应分别指定每个实验。不要传整个 results。
- --family 按 template_name 精确匹配，可重复使用。缺失模板时使用 problem_type。--budget 和 --seeds 控制配对条件及轨迹抽查范围，运行表覆盖统计仍保留所有预算。默认 30 次评价、种子 0 1 2，候选池见 audit.json。
- 下列第二条使用仓库中已有引用的扩充实验作为路径示例，仅在该实验存在时使用。--extra-only 可跳过清单内各批次的运行数据。

```bash
python3 -m scripts.experiments.structure_study.audit_data --family thmf --budget 30 --seeds 0 1 2
python3 -m scripts.experiments.structure_study.audit_data --extra results/expansion_20261110_budget30/ex_optimcontrol_inverse_v2_balance
```

## 读报告

1. 先看 summary.md 的缺表、批次覆盖、同编号冲突及清单日期。无可关联运行时仍输出诊断并返回 1。参数、配置或输出错误返回 2。返回 0 表示读到了关联运行，不保证数据通过质量检查。
2. distinct_instances 按范围、家族和 instance_id 去重。同一实验内允许跨分片，禁止跨实验拼接缺失的算法或种子。pair 指 SciPy Powell 和 Nelder-Mead。pool9 指固定九算法池，允许同批包含额外算法。每个实例只需存在一组相同且明确的墙钟上限满足条件。不同实例的上限可以不同，正式研究前还需按上限分层。
3. linked 要求每个算法和种子对应唯一单元，运行表和汇总表身份相符，事件序号恰为 1 到 num_evals，且在指定预算内至少尝试一次。exact 进一步要求跑满预算。保留失败与不可行结果，提前停止和超预算单列。不要直接以跑满或事后成功为条件筛选测试集。
4. exact_io 额外要求 trajectory.json 长度与事件数相符，每一步状态为 ok、有完整具名决策变量和数值输出，声明了 primary_metric 时还要求该输出有效。只检查字段和长度，未逐值验证事件与轨迹。缺失主指标定义的旧数据见 unknown_primary_metric。重复输入按同实例内各步具名数值参数精确相等计数，identical_input_sequences 统计同候选算法跨种子相同的完整输入序列组，不能证明种子独立。
5. THMF 六参数指 k1 至 k5 和 Bi。six_inputs_and_meantemp 只认轨迹显式记录且具有有效平均温度的完整输入。少于六个参数时需另查历史模型配置，禁止沿用当前默认值。distinct_six_input_points 在单个实验内去重，不能保证边界条件、网格和模型版本相同。
6. audit.json 的 bundles 逐批列出算法、种子、预算、墙钟上限、任务、求解状态、轨迹覆盖。conflicting_task_ids 只检查同家族同编号的部分任务字段。没有冲突也不能证明批次完全可合并。审计静态归档时优先按标准 runs 路径读轨迹，并用只读 SQLite 历史索引兼容旧路径。请对已停止写入的批次执行，避免读取到正在更新的数据。

## 本地合成测试

```bash
python3 -B -m unittest discover -s tests -p test_structure_audit.py -v
```

## E1 / E2 补充批离线分析

在仓库根目录传入服务器本次补充审计生成的 JSON。无需重跑审计或启动仿真。

```bash
python3 -m scripts.experiments.structure_study.study results/structure_study/audit_20261213_151430/audit.json
```

程序只读取审计标记为 supplement 且位于 results/expansion_20261110_budget30 下的实验。按每个实验的 problem_instance、optimizer_run、run_summary、iteration_event 重建九算法和两算法样本。配置与审计相同，种子为 0/1/2。按家族及实例编号去重，不跨实验拼接。若存在冲突元数据或多个完整块，则排除并在 diagnostics.json 中计数。墙钟上限在一个块内相同，跨块分布另列。核对新旧样本数后再解读结果。

- summary.txt 汇总各算法短运行数、记录的终止原因及留出结果。终止标记 unknown 代表缺字段，不能推定早停原因。无有效可行解的运行也保留。
- performance_and_search.csv 在九算法样本上分别按家族（task 为 *）和任务分组。参照 run_pool9_factorial.py 的有界损失，取预算内最低可行损失 L，分数为 0.5 + atan(L)/π，无有效可行解记 1。提前停止后沿用最后的最好可行值。loss_5/10/20/30 是该分数均值。best_at 仅对找到可行解的运行取平均。axis_fraction 是相邻记录只改变一个归一化坐标（阈值 1e-10）的比例；step_length 为相邻记录的归一化欧氏距离；repeat_fraction 是单次运行内精确重复的点数占比。运动统计排除坐标不全的轨迹，分母见 movement_runs。种群算法的相邻提交顺序不能解释成一个粒子的运动轨迹。
- powell_vs_nm.csv 独立使用配对齐全的实例，gain_powell 为 Nelder-Mead 减 Powell 的分数。按三个种子判断同向、冲突或含并列，1e-10 只用于判断数值并列，不代表工程上重要的差异。重复轨迹不能当独立证据。
- holdout.csv 做两个探索性对照。box5 将同家族相同具名输入区间按哈希分为五折，缺少区间时退回实例编号。它不能识别所有共享物理来源的派生任务。lofo 留完整家族。固定算法在每个训练折按家族等权选择。候选规则按目标类型和有无约束分组，训练组少于 20 例时沿用固定算法，否则用组内家族等权最优算法。各实例先平均三个种子，再按家族汇总。gain 为固定算法分数减规则分数，harm 为变差比例，changed 为换用其他算法比例。

上述分数依赖物理量单位。收益不是百分比，不能解释为实际提速或统计显著性。分析使用历史记录，不拟合六维物理代理，不将本轮数据并入 training。

## E3 / E4 逐实例比较与历史物理响应

在服务器项目根目录执行，沿用上次 supplement 审计。只读已停止写入的批次，无需运行优化器或仿真。使用 Python 3.9+ 标准库。

```bash
python3 -B -m scripts.experiments.structure_study.landscape results/structure_study/audit_20261213_151430/audit.json
```

程序复用 E1/E2 的九算法纳入逻辑，家族计数与审计不一致时停止。输出到新的 results/structure_study/e34_时间戳 目录和同名 .tar.gz。Reports 行给出回传包路径。包内包含算例元数据、目标表达式和逐运行摘要，不含完整轨迹，不要提交到 Git。

### E3　九算法优势分布

- instances.csv 按家族和实例编号给出三种子平均分冠军、前两名差距、三个单种子均独占第一的算法、各算法不同输入序列数，以及以 NGOpt 为基线的收益。差距小于等于 1e−10 记并列，另统计领先超过 0.005 的实例作为敏感性检查。all_infeasible 指全部 27 条运行均无有效可行结果。
- oracle_gain 使用本例三种子均值最低的算法。held_seed_gain 轮流用两个种子确定本例冠军，在第三个种子上计分，若并列则等权平均并列候选的测试损失。它检验同一实例重做时能保留多少收益，不能部署到新实例。重复输入序列会抬高表观一致性，需结合 distinct_ 各列检查。prefix_equal 仅统计同一种子 Hyperopt TPE 与 Random 都有至少 20 个完整输入且前 20 点逐坐标相同的次数，分母为 prefix_eligible。
- portfolio.csv 中 all 行的收益按家族等权。各家族及任务行另计算逐次剔除一个具名输入区间后的平均 TPE 收益极值。相同区间按变量名排序合组，缺失时按实例编号。区间不能保证隔离所有共享物理来源。
- runs.csv 记录四个检查点、实际评价数、终止原因、最优可行原始损失 raw_best、输入序列摘要及可获取的 runs.jsonl 耗时。raw_best 缺失时没有有效可行解，不能跨量纲直接平均。tasks.jsonl 提供任务字段及可获取的 dataset.jsonl 表达式，不执行表达式。diagnostics.json 记录缺表、关联异常及代码摘要。

### E4　局部响应与目标可达性

探索对象限于 Obstacle 的 active_frac、u_mean 和 Inverse 的 J、u_l2，要求目标匹配、无约束、版本和目标值明确。旧批次缺少这些字段时仅进入 E3。按 E1/E2 的输入区间分五折。对每个测试例，只取其他折中家族、problem_type、family_version 和变量名集合相同的 Hyperopt Random 物理观测。核对 trajectory.json 具名输入与事件序列后，只用成功步骤，允许供体任务目标不同。相同物理点取中位数。隐含固定参数、网格及模板文件的一致性仍需核实。

- 用待测区间把点归一化至单位盒，仅保留盒内点。中点最大坐标距离不超过 0.2 为近区，其余为远区。要求两区各至少 5 个不同点，共至少 2 个供体区间。比较从两区各均匀无放回抽 5 点的期望最小绝对目标误差，按顺序统计量精确计算。reach 为近区减远区，正值表示远处更有希望。
- 预设探索规则在局部响应标准差低于全域的一半且 reach 为正时换用 Hyperopt TPE，其余情况保留 NGOpt。覆盖不足也保留并计入分母。reach.csv 的 gain_ 为不加条件换算法的收益，policy_ 为按规则切换的收益，均相对 NGOpt。相同切换条件另测 Random 和 Optuna TPE。vs_fixed 和 vs_task 分别将主规则与全部训练折样本的家族等权最优固定算法、训练折同家族同任务最优算法比较，缺少同任务时回退训练折固定算法。只有一个折时留空。
- 这些半径、点数和阈值是本轮探索设定。历史随机采样也受区间分布影响。留出不等于独立确认，尤其当前任务已参与假设形成。若无匹配任务则不生成 reach.csv。检查诊断和分任务支持数后再解释收益。
