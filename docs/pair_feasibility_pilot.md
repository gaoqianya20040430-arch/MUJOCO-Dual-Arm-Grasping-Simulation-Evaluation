# 开发集试验：碰撞与可达性的配对排序

## 范围和冻结方案

用户在 M1 结论后要求“继续”，本轮采用上轮推荐的碰撞＋可达性方向。M1 质量分布结果保持只读，不再扩大铰链网格。本轮是 **M5 方法的开发集先导验证**，不是完成 M2–M4 后的论文正式基准，也不是测试集结果。

保留原地面场景。10 个已有 GSO 物体均已被历史实验查看过，只能标记为开发物体，不能重新命名为未见测试物体。本轮种子固定为开发 seed=3，不运行测试 seeds 4001–4005。以后 M2 的 60–100 个物体划分与地面/桌面选择仍需另行确认冻结。

输入来自 `results/scanned_objects/hybrid_soft/candidates_scene_gso_*.npz`，每物体原始顺序前 min(40,N) 个，总计 328 个；剪刀没有候选，仍计入物体覆盖率和固定预算指标。原始 NPZ 不改、不补位、不重新生成，不根据预演决定是否执行样本。

新 preset `config/pair_feasibility_eval.yaml` 保留 hybrid_eval 的 minjerk、碰撞拒绝、碰撞规避、1 mm 穿透容差、0.005 rad 初始关节扰动和完整 integration state 恢复，**显式打开已有 enforce_reach**，沿用 40 mm/30° 的既定阈值。旧实验成功率不能直接与此新 preset 混合。

### 新增独立预演

`bimanual_grasp/perception/pair_feasibility.py` 在新的 MuJoCo Data / Mink Configuration 中，用同一规划器和 QP 参数跟踪 S1/S2 的同步 TCP 路径。只积分命令中的机械臂和基座关节，物体、手指状态保持初始值；不调用动力学 `mj_step`，不读取执行标签、接触力或闭合/抬升结果，不修改 live context。

特征包括：原有指垫接近/估计宽度闭合筛选；S1/S2 端点双臂最大位置/旋转残差；沿预演路径的禁用接触穿透和第一碰撞对；原规划器腕部间距检查。接触查询仅用于静态几何相交检测。位置残差 / 40 mm 与旋转残差 / 30° 取最大值作为归一化 reach residual。

预演只覆盖模型中已启用的碰撞几何，并非所有真实机器人的外形。它是局部 IK、离散时间、固定手指/物体姿态的近似：没有执行器跟踪、真实闭合、物体位移、抬升/保持动态，也不证明全局不可达或连续无碰撞。执行阶段原有 guards 全部保留。

### 四种排序消融，先登记后运行

| 方法 | 固定排序键 |
|---|---|
| original | 输入 candidate_id 升序 |
| pads | 指垫检查通过优先，再按原 ID |
| reach | reach 残差达标优先，再按归一化残差，最后原 ID |
| combined | 三项全部通过优先，再按失败分项数、归一化残差、原 ID |

排序阶段不删除预测不通过的候选；预算内仍按冻结键给出 Top-k。另独立报告把各方法当作硬筛选时会拒绝哪些真实成功和碰撞失败，避免只报筛后成功率。对空池不补样本。

运行程序先生成 **全物体全部预测**、保存 `predictions.csv` 和 SHA256 checkpoint，再开始任何真实抓取。328 个候选全部执行一次，四种排序共用完全相同的候选结果。每物体用共同 `paired_noise_rng(3,scene,0)`，候选之间恢复完整状态。所有新输出路径必须不存在；配置、候选和代码 SHA256 在结果出现前写入 `run_config.json`，结束后复核配置、候选和预测未变化。

### 指标与推断

- 主指标：macro 固定预算 Precision@5 / @10；缺少候选的预算槽记为未成功，10 个开发物体等权。辅报有候选槽位的 precision、物体成功覆盖率，以及筛选成功保留数、误删数、碰撞拒绝召回。
- 比较同物体的 Top-k 结果差，按 **物体** 配对聚类 bootstrap 2000 次（seed=0），包括零候选物体。不把同一共享初始条件下的候选当作独立环境重复。
- 同一候选的“硬筛选接受且成功”标签作精确 McNemar 描述；该标签只测成功保留，筛选无法使原本物理失败变成功。由于候选共享物体和初始条件，原始 McNemar p 值不能替代物体聚类推断。
- 预登记支持条件：combined 的 macro 固定预算 P@5 相对 original 的物体配对 bootstrap CI 下界 >0，且 P@10 不下降。即使通过，也只算开发集证据。
- 不能因为看到标签而改变阈值或挑物体；任何后续变化要新方案、新输出和理由。预测错误与误拒成功均保留。

## 命令与预算

均从 `dual_arm_example/` 执行。本机 Python：`C:\Users\gaoqi\AppData\Local\Python\bin\python.exe`。

```powershell
python tools/run_pair_feasibility.py --smoke --out results/paper_pair_feasibility_v1_smoke
python tests/test_pair_feasibility.py -v
python tools/run_pair_feasibility.py --out results/paper_pair_feasibility_v1_dev
```

冒烟使用 mug、bowl、hammer 各前三个候选，共 9 次：先完成全部预演，再完成全部执行，约 15 秒；无运行异常。按此预估正式先导实验在 2 小时以内，程序也内置预算预警。没有安装依赖或修改旧资产/结果，默认入口行为不变，不提交或推送 Git。

## V1 正式结果：没有达到排序改善门槛

正式输出：`dual_arm_example/results/paper_pair_feasibility_v1_dev/`；分析：`dual_arm_example/results/paper_pair_feasibility_v1_analysis/`。约 486 秒完成预演和执行，其中全候选预演约 156 秒。全部 328 个候选执行完毕，总成功 **151/328**，有成功的物体 **5/10**。真实成功标签在各排序间完全共用，不是四套不同物理结果。

| 物体 | 全候选成功 / 执行数 | 原排序 Top-5 成功 | V1 combined Top-5 成功 |
|---|---:|---:|---:|
| airplane | 0/40 | 0/5 | 0/5 |
| bottle | 39/40 | 5/5 | 5/5 |
| bowl | 25/40 | 5/5 | 2/5 |
| box | 40/40 | 5/5 | 5/5 |
| frypan | 0/40 | 0/5 | 0/5 |
| hammer | 0/40 | 0/5 | 0/5 |
| mouse | 0/8 | 0/5 | 0/5 |
| mug | 31/40 | 3/5 | 4/5 |
| rhino | 16/40 | 4/5 | 3/5 |
| scissors | 0/0，无候选 | 0/5 固定预算 | 0/5 固定预算 |

Top-5 固定预算共 50 槽，实际可用候选槽 45；Top-10 共 100 槽，实际可用 88。空槽保留在固定预算分母内；它们不是实际运行过的失败试验。

| V1 排序 | Top-5 成功 / 固定预算 | Top-10 成功 / 固定预算 | P@5 相对原排序差与物体配对 95% CI |
|---|---:|---:|---:|
| original | 22/50 | 40/100 | 参考 |
| pads | 22/50 | 40/100 | 0 pp [0, 0] |
| reach，按残差重排 | 18/50 | 36/100 | −8 pp [−24, +4] |
| combined，按失败数/残差重排 | 19/50 | 37/100 | −6 pp [−20, +4] |

原排序 P@5 的物体聚类 CI 为 16%–72%，combined 为 14%–64%；combined 的 P@10 差为 −3 pp，CI [−16,+10]。预注册的改善门槛未通过，结论为 `not_supported_on_development_pilot`。不能把开发集中的数值变动包装为方法提升。

### 碰撞风险预测有信号，但不能直接当抓取质量分数

全部 328 次中有 131 次碰撞失败、10 次被执行器明确标记为 reach/approach failure（仅指实际观察到的终止原因，并非全局可达性的真值）。

| 硬筛选规则 | 接受 / 全部 | 保留真实成功 / 全部真实成功 | 误拒成功 | 拒绝碰撞失败 / 全部碰撞失败 | 拒绝已观察 reach failure |
|---|---:|---:|---:|---:|---:|
| pads | 320/328 | 150/151 | 1 | 7/131 | 0/10 |
| reach | 317/328 | 151/151 | 0 | 1/131 | 10/10 |
| combined | 187/328 | 144/151 | 7 | 105/131 | 10/10 |

combined 排除了 105/131 次碰撞失败，但漏过 26 次；误拒 bowl 1 次、mug 4 次、rhino 2 次真实成功。7 次误拒中 1 次由 pads 引起、6 次由预演 path_clear 引起，reach 项没有误拒真实成功。逐项明细位于 `false_rejected_successes.csv` 与 `missed_collision_failures.csv`。

同候选的原始成功保留与 combined 硬筛选成功保留，7 对从成功变为拒绝、0 对反向变化；精确 McNemar p=0.015625。此处 p 只作描述，候选共享初始状态且存在物体聚类，不据此推断独立环境总体。即使条件接受成功率为 144/187，也不能说真实成功从 151 增加了；过滤会损失 7 个原本成功候选。

预演的价值目前是提前标记风险；V1 使用 IK 残差在通过的候选内部重新排序，却可能覆盖上游抓取质量。例如 bowl 的 Top-5 从 5/5 变成 2/5。该现象提示“容易到达”与“能稳定抓住”是不同性质。

## V2：明确标记的事后开发分析

在查看 V1 结果之后，新增可选 `priority_ranking_key`，只按“通过风险门控优先，组内保持原 candidate_id”排序。**这是受 V1 负结果启发的规则变化，不能称为提前注册的独立验证。** 没有修改 V1 输出、阈值、候选或结果标签，也没有把该规则打开为默认行为。

`tools/analyze_pair_priority.py` 在新的输出目录中，先保存改动原因、固定规则、源表/候选哈希和命令，再计算结果。V2 输出：`dual_arm_example/results/paper_pair_priority_v2_exploratory/`；不新增物理执行次数。V1 的四种排序逻辑保持原样，新增测试明确检查两版的不同排序语义。

| 事后开发排序 | Top-5 | Top-10 | P@5 差的描述性 CI | P@10 差的描述性 CI |
|---|---:|---:|---:|---:|
| original | 22/50 | 40/100 | 参考 | 参考 |
| pads，保留原顺序 | 22/50 | 40/100 | [0,0] pp | [0,0] pp |
| reach_gate，保留原顺序 | 24/50 | 46/100 | [0,+12] pp | [0,+16] pp |
| combined_gate，保留原顺序 | 25/50 | 45/100 | [0,+14] pp | [0,+15] pp |

combined_gate 相比原排序在同一开发数据上多选中 3 个 Top-5 成功、5 个 Top-10 成功；但 CI 下界仍是 0，且这些区间没有校正看到 V1 结果后修改规则的适应性选择。**V2 只能作为后续冻结验证的候选，尚未成立；不能用它抹去 V1 负结果。** reach_gate 在本轮 Top-10 也优于 combined_gate，因此不能声称更复杂的联合规则在所有预算上都更好。

## 图表与复现

![V1 固定预算 precision 与物体聚类 CI](../dual_arm_example/results/paper_pair_feasibility_v1_analysis/precision_at_k.png)

![V1 各物体 Top-5 对照](../dual_arm_example/results/paper_pair_feasibility_v1_analysis/per_object_top5.png)

```powershell
python tools/analyze_pair_feasibility.py --run results/paper_pair_feasibility_v1_dev --out results/paper_pair_feasibility_v1_analysis
python tools/analyze_pair_priority.py --source-analysis results/paper_pair_feasibility_v1_analysis --out results/paper_pair_priority_v2_exploratory
python tests/test_pair_feasibility.py -v
python tests/test_pair_collision.py
python tests/test_hybrid.py
python tests/test_integration_restore.py
python tests/test_core.py
```

上述目录已存在，复现需换成新 `--out`，工具会拒绝覆盖。V1 预测表 SHA256：`a04021c94a5083d729cbc03a07dbc6a49ca7c479e8aee89f8d2052813526269c`。候选、配置和场景输入哈希以及预测 checkpoint 均通过结束后核验。328 条试验对应 1640 条阶段记录，每个 trial 恰为 S1–S5 五行。

测试：新增 **7/7**，相关回归 **22/22**（pad collision 5、hybrid 3、状态恢复 1、core 13），总计 **29/29**。涵盖不调用动力学、不改变 live state/IK configuration、重复/顺序确定性、排序不读标签、Top-k 不补样本、统计空/固定样例、输出防覆盖，以及 V2 保留原序而不改变 V1。未安装新依赖；未提交 Git；旧资产和实验结果未改。

## 结论、限制与下一步

- **V1 排序改善不成立。** 几何预演能标记大量碰撞风险，但按 IK 残差取代原抓取排序在本轮变差。
- **V2 尚未验证。** 保留上游抓取质量顺序的风险门控在同一开发样本中有正数值变化，仍需冻结规则后用其他开发初始化复验；不能把 seed3 再当独立确认数据。
- 仍只有 10 个已见开发物体、一个物体共享一个初始化；没有未见对象泛化证据。151/328 总成功与 5/10 物体成功覆盖没有被排序改变。
- 模型使用已知仿真碰撞几何与关节状态；尚未验证实际深度/标定误差。这是几何预演，不是已经训练好的 sensing 几何学习模型。
- 预演总耗时约 156 秒，而原排序 Top-5 被选试验执行约 46 秒；有显著额外计算开销，没有证明在线总耗时更优。
- 下一步建议：固定 source-preserving gate 规则和阈值，再做其他开发种子的重复验证与按物体聚合；将风险预测与上游抓取质量分开建模。扩大到 M2 前仍需决定地面/桌面设置，选择并冻结 60–100 个物体及开发/测试划分。
- M2 大规模协议、M3 扩规模、学习模型、未见测试集、H2 朝向反事实实验未完成。本轮不以开发重分析替代这些里程碑。
