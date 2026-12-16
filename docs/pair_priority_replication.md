# V2 保留抓取原序的门控：冻结规则开发复验

> 后续更新：禁遥测设置生效后，seed2 已在新目录补跑，656 次双种子汇总已完成；最新结果见 [恢复后的完整报告](pair_priority_recovered_replication.md)。本文保留原登记与当时中断记录，原部分分析文件未覆盖。

**当前状态：种子 1 完成，种子 2 被自动审批拦截，双种子复验未完成。以下 656 次是原登记计划；实际完成的正式试验为 328 次，双种子主结果未计算。**

本轮承接 `pair_feasibility_pilot.md`，不把 seed3 的事后改进当作独立验证。用完全相同的 V2 门控规则、阈值、候选池，在开发 seeds 1、2 下重新计算预演并执行抓取。它们是历史上使用过的开发种子，物体也是已查看过的开发物体；因此这是冻结规则的开发复验，**不是盲测或未见物体测试**。

## 先登记方案

父实验：`dual_arm_example/results/paper_pair_priority_v2_replication/`，先保存 `run_config.json` 后才运行任何冒烟或正式结果。配置中记录输入候选/场景/配置 SHA256、代码 SHA256、命令、种子、候选 ID 范围、指标与支持条件。

- 保留原始地面场景和 `pair_feasibility_eval.yaml`：0.005 rad 共同关节扰动、完整状态恢复、原碰撞/可达性判据不变。
- 原 hybrid_soft 每物体前 min(40,N) 个，共 328 个；每个种子全部执行，正式共 656 次。无候选的 scissors 也进入固定预算指标分母，不补位、不删除失败。
- 原排序、pads、reach_gate、combined_gate 四种方法。所有门控均为“通过优先，组内 original candidate_id 升序”，不用 IK 残差或失败分项数量替代抓取原序。
- **主比较固定为 combined_gate 对 original**。reach_gate 仅为消融，不能在看到结果后把更好的方法改成主假说。
- 每种子先写完所有候选的 `predictions.csv` 和 checkpoint，再开始任何真实执行，执行预测拒绝的候选以核验误拒。
- 主指标为 macro 固定预算 P@5、P@10；缺少候选的槽位计为未成功的预算，不冒充实际执行过的失败。
- **先在物体内部平均 seeds 1、2 的分数，再对 10 个物体作 5000 次配对 bootstrap（seed=0）**。不能把两个种子当成 20 个独立物体，或把 656 次试验视为独立环境。
- 支持条件：combined_gate 的聚合 P@5 差 CI 下界 >0，聚合 P@10 差≥0，而且每个种子的 P@5、P@10 均不下降。未通过就原样报告，不换种子、方法或阈值。
- 辅报误拒成功、碰撞/已观察 reach failure 拒绝、物体覆盖率，以及同候选成功保留标签的描述性 McNemar；原始 p 值不替代聚类推断。
- 每个种子用 mug/bowl/hammer 前 3 个候选冒烟，单独输出，共 18 次；这些重复不进入正式统计。
- 预算按上一轮预估约 2×486 秒加冒烟，低于 2 小时。两个独立进程可同时运行，分离 MuJoCo 数据、随机数和输出目录。
- 不运行 heldout objects / seeds 4001–4005，不新增依赖，不改旧资产或结果，不提交 Git。

## 代码和命令

`tools/run_pair_feasibility.py` 新增可选 `--seed {1,2,3}` 和 `--priority-gates`；默认仍为 seed3 / V1 语义。`tools/validate_pair_priority.py` 负责运行前冻结与运行后聚合。新增两个测试验证物体内平均和测试种子拒绝。

从 `dual_arm_example/` 运行，本机 Python 为 `C:\Users\gaoqi\AppData\Local\Python\bin\python.exe`：

```powershell
python tests/test_pair_feasibility.py -v
python tools/validate_pair_priority.py --prepare --out results/paper_pair_priority_v2_replication
python tools/run_pair_feasibility.py --seed 1 --priority-gates --smoke --out results/paper_pair_priority_v2_replication/smoke_seed1
python tools/run_pair_feasibility.py --seed 2 --priority-gates --smoke --out results/paper_pair_priority_v2_replication/smoke_seed2
python tools/run_pair_feasibility.py --seed 1 --priority-gates --out results/paper_pair_priority_v2_replication/seed1
python tools/run_pair_feasibility.py --seed 2 --priority-gates --out results/paper_pair_priority_v2_replication/seed2
python tools/validate_pair_priority.py --summarize results/paper_pair_priority_v2_replication --out results/paper_pair_priority_v2_replication_analysis
```

运行目录一旦存在不可复用；复现需使用全新的 `--out`。seed3 旧结果不纳入本轮主估计。历史候选来源仍复用已有文件，本轮没有候选生成/训练步骤。

## 审批中断：种子 2 暂停，不执行双种子主推断

两个种子各 9 次冒烟均完成，无运行异常。正式种子 2 启动后，自动审批报告向一个未核验的 Visual Studio 端点建立外部遥测连接，载荷未知，因此拒绝继续该运行。原定仿真授权不包含无法核验的实验信息外发。

没有通过换入口、间接执行或覆盖输出来重试被拒绝的种子 2。其目录目前仅有 `run_config.json`，没有完整预测 checkpoint 或正式候选执行表，不能纳入统计，也不能计作 328 次失败。

已检查启动配置和项目入口的显式网络/遥测调用，没有定位到该连接来源；这不足以证明依赖或环境没有遥测。进一步读取系统进程信息的 CIM 查询受到权限限制，所以端点和载荷仍无法核验。不声称外发数据已被证明为空，也不擅自更改系统防火墙或全局网络设置。

原登记种子 2 命令在上文仅作为追溯记录，**不得据此绕过拒绝或直接重试**；需要先核验/关闭遥测或获得对应授权，并为补跑使用新的输出目录。旧的中断目录保持只读。

未受影响的种子 1 继续完成。新增 `tools/summarize_priority_partial.py` 单独生成部分报告，`primary_two_seed_result` 必须为空；如果另一种子已经完成，该工具会拒绝只取其中一个种子，防止选择性报告。原双种子汇总工具和冻结协议保持不变。

```powershell
python tools/summarize_priority_partial.py --root results/paper_pair_priority_v2_replication --seed 1 --out results/paper_pair_priority_v2_seed1_partial_analysis
```

测试：新增/扩展测试 11 项、相关回归 22 项，合计 **33/33** 通过。另用真实冒烟数据在临时目录验证双种子聚合（18 条试验、90 条 stage、3 个物体簇）和单种子缺失处理（9 条试验、45 条 stage、缺失 seed2、不补零、主结果为空）。冒烟均不加入正式试验计数。

## 种子 1 完成结果：仅作部分报告

种子 1 在约 481 秒完成预演和执行，实际成功 **152/328**。正式结果：`dual_arm_example/results/paper_pair_priority_v2_replication/seed1/`；部分分析：`dual_arm_example/results/paper_pair_priority_v2_seed1_partial_analysis/`。328 条候选试验对应 1640 条阶段记录，输入、冻结代码和预测 checkpoint 哈希核验均通过。

| 排序 | Top-5 成功 / 固定预算 | Top-10 成功 / 固定预算 | P@5 差的物体聚类 95% CI | P@10 差的物体聚类 95% CI |
|---|---:|---:|---:|---:|
| original | 22/50 | 40/100 | 参考 | 参考 |
| pads | 22/50 | 40/100 | [0,0] pp | [0,0] pp |
| reach_gate（消融） | 24/50 | 46/100 | [0,+12] pp | [0,+16] pp |
| combined_gate（预注册主方法） | 25/50 | 45/100 | [0,+14] pp | [0,+15] pp |

固定预算中 Top-5 实际可用 45 槽、Top-10 实际可用 88 槽，其他是候选缺失的预算槽，并非实际执行失败。聚类单位为 10 个物体；这里只计算可用 seed1 的描述性区间，不是原登记的双种子聚合区间。P@5、P@10 数值与先前 seed3 的 V2 事后分析相同，但本轮确实重新生成 seed1 预测并执行全部候选；seed3 没有混入统计。

combined_gate 若作硬筛选，会接受 187/328，保留 145/152 个真实成功、误拒 7/152，提前拒绝 104/130 次观察到的碰撞失败。排序本身并没有改变实际成功总数 152，也没有证明无误拒。

本轮逐物体真实成功：airplane 0/40、bottle 39/40、bowl 26/40、box 40/40、frypan 0/40、hammer 0/40、mouse 0/8、mug 31/40、rhino 16/40；scissors 无候选。有成功物体仍为 5/10，没有扩大原来无成功物体的覆盖率。

![种子1部分结果；双种子主结果仍不可用](../dual_arm_example/results/paper_pair_priority_v2_seed1_partial_analysis/partial_precision_at_k.png)

### 结论与需要处理的事项

- **尚未成立。** 当前可用开发初始化下有数值改善，但 CI 下界仍是 0；双种子复验的预注册支持判据也不能在缺失种子时计算。
- 机器可读状态为 `INCOMPLETE_TWO_SEED_REPLICATION`，`primary_two_seed_result: null`。缺失种子不补零、不重标成失败、不以 seed3 代替。
- 工具、预注册方案、33 项测试及聚合检查已完成，模型规则未根据本轮结果改动。旧资产、旧结果和中断目录保持只读，未安装依赖或提交 Git。
- 下一步需要先处理遥测拦截：核验来源/载荷或禁用相关外连后，再决定是否补跑 seed2。不能通过换入口或间接执行绕过审批；补跑也需新输出目录与明确的来源记录。
- 不建议在端点、载荷仍未知时直接放行遥测。当前源码检查未定位来源、系统进程核查受权限限制，因此没有声称该外连已被证明安全。
