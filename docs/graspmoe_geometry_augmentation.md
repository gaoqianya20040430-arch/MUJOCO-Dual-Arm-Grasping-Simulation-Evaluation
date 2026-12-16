# GraspMoE 几何分支补充消融（2026-12-12）

本轮目标是补足困难物体的抓取位置和接近方向，不调整成功阈值、融合配额或碰撞检查。
实现基于本机已安装、固定版本的官方 GraspGen-X GraspMoE planner。
它是在当前双臂流水线里的 OBB 分支补充试验，不等同于原作者的端到端 benchmark。

## 生成和对照

- 每个物体原来保存的 100 个 diffusion 姿态和分数保持逐位不变。
- 调用官方 GraspMoE 生成并由原判别器评分 OBB 候选，丢弃它新采样的 diffusion 分支，
  只将 OBB 部分拼到已有 diffusion 响应后面。原始响应 hash 与模型 provenance 随文件记录。
- sparse：每物体 50 个 OBB 候选，10 yaw × 5 深度，主要围绕中心的顶向下抓取。
- dense-topandside：沿长轴以 1 cm 采样，覆盖顶部和 4 个侧面；10 物体共增加 33,700 个 OBB 候选。
- 两种模式保持原来的 0.35 分数阈值、几何检查、NMS、单爪 300 上限、最多 40 对网络候选。
- 融合保持 3:1 规则/网络配额与软风险排序，使用 `hybrid_eval.yaml`、同一已有点云、初始扰动种子 1/2。
- 输入物体位置、质量、摩擦和地面高度不变；没有训练、抬高物体或根据成功标签选择密度模式。

这不是相同生成预算：dense 生成和检查的候选更多。只对执行预算做配对控制，不宣称生成效率更高。

## 可追溯分支和拒绝原因

新增 `--planner graspmoe` 离线导入模式，默认 diffusion 模式仍只接受 diff 标签。
每对候选的 `pair_single_branches` 记录两个 single 来自 diff 还是 obb。
融合文件通过 `meta.hybrid.provenance` 索引回对应网络候选，能追溯实际执行是否包含 OBB。
`graspmoe_validation/selected_branch_audit.json` 记录各物体实际选中的 OBB 相关候选数。

几何过滤现在可选记录首个拒绝原因：邻域点不足、闭合区域点不足、物体/手指或掌部重叠、
开口范围、两侧支撑不足、地面间隙。计数不能解释为互斥的物理根因，因为一个候选可能同时违反多个条件。
诊断不改变过滤结果；10 个物体的旧 diffusion 候选数组已逐位回归核对一致（meta 新增诊断字段除外）。

剪刀示例：dense OBB 的 1,295 个高于阈值候选中，572 个首先因地面间隙被拒，
491 个因闭合区域点不足、194 个因几何重叠、4 个因两侧支撑不足、2 个因开口范围被拒，
32 个通过 single 几何检查；NMS 后保留 18 个，配对距离阶段全部失败，最终仍无双臂候选。
因此不能把“18 个 single”解释为剪刀已可双臂抓取，也没有放宽距离约束来制造候选数。

## 执行预算

旧融合控制组每种子 328 次，总 656 次，复用上一轮相同配置下的执行数据。
sparse 组每种子也是 328 次。dense 为鼠标多产生 5 对可执行候选，每种子共 333 次。
最终表分别报告：与控制组同 scene/seed 预算的前 656 次，以及 dense 多出的 10 次尝试。
额外尝试不能混入同预算成功率来宣称提升。
两种新模式共新增 1,322 次执行；复用控制组 656 次，汇总表共涉及 1,978 次。
这些仍是已有物体/点云和开发条件，不是新物体泛化验证。

## 物体回放

dense 飞机在种子 1/2 下各成功 1/40；种子 1 的候选 31 已按同一共享扰动回放：
抬升 0.2840 m，保持 2.0 s，双臂 contact_ratio=1，无检测到的不允许穿透，max_slip=0.0193 m。
这说明有了稀少可用抓取，不能称作已稳定解决飞机。
清晰视角图和原始回放指标在 `graspmoe_validation/airplane_replay_closeup/`。

sparse 锤子在种子 1/2 下各成功 3/40；种子 1 的候选 7 已回放：抬升 0.2997 m、保持 2.0 s，
contact_ratio=1，无检测到的不允许穿透。结果在 `graspmoe_validation/hammer_replay/`。
回放工具已补齐 scene_repeat 噪声恢复，拒绝不具备可追溯扰动的 sequence 噪声回放。

## 文件与复现

仓库根目录，输出目录需为空：

```powershell
& .graspgenx-venv/Scripts/python.exe dual_arm_example/tools/augment_graspmoe.py --obb-density sparse --out dual_arm_example/results/scanned_objects/new_moe_sparse_responses
& .graspgenx-venv/Scripts/python.exe dual_arm_example/tools/augment_graspmoe.py --obb-density dense-topandside --out dual_arm_example/results/scanned_objects/new_moe_dense_responses
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/tools/run_graspgenx.py --mode import --planner graspmoe --responses dual_arm_example/results/scanned_objects/new_moe_dense_responses --out dual_arm_example/results/scanned_objects/new_moe_dense_candidates
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/tools/build_hybrid_candidates.py --network dual_arm_example/results/scanned_objects/new_moe_dense_candidates --soft-risk --out dual_arm_example/results/scanned_objects/new_moe_dense_hybrid
```

执行使用 `run_eval.py --config config/hybrid_eval.yaml`，其余参数同上一轮融合实验。
本轮现成数据：`graspmoe_responses/`、`graspmoe_dense_responses/`、
`graspmoe_candidates/`、`graspmoe_dense_candidates/`、`graspmoe_sparse_hybrid/`、`graspmoe_dense_hybrid/`。
执行在 `graspmoe_validation/{sparse,dense}_seed{1,2}/`；几何诊断在 `graspmoe_dense_diagnostics/`。
最终用 `python dual_arm_example/tools/summarize_graspmoe.py` 生成共同预算和额外尝试的分开统计。

新增诊断测试 2 项通过，桥接回归 5 项、core 13 项也通过；实际执行另核查阶段数和成功条件。

## 最终对照结果

本轮 1,322 次新增试验均完成，另外复用上一轮完全相同执行设置的 656 次控制组。
汇总涉及 1,978 次执行、9,890 条阶段记录，未出现未处理异常；成功行通过原碰撞、抬升和保持标准核验。

| 固定模式 | 共同预算成功 / 试验 | 成功率 | 共同预算碰撞失败 | 有成功物体 |
|---|---:|---:|---:|---:|
| 上一版融合 + 软排序 | 318/656 | 48.48% | 260 | 5/10 |
| 加 sparse OBB | 326/656 | 49.70% | 254 | 6/10 |
| 加 dense-topandside OBB | 319/656 | 48.63% | 250 | 8/10 |

sparse 比上一版多成功 8 次，提高 1.22 个百分点；相对原规则同条件的 301/656，多成功 25 次。
dense 比上一版只多成功 1 次，但扩大了成功物体覆盖面。没有根据已知物体标签拼接两种模式的最好结果。
鼠标 dense 的额外 10 次试验单独计数为 0 成功；dense 全部试验是 319/666，不能用它替代共同预算列。

两个种子合计的关键物体结果（每个最多 80 次共同预算）：

| 物体 | 上一版 | sparse | dense |
|---|---:|---:|---:|
| 飞机 | 0/80 | 0/80 | 2/80 |
| 平底锅 | 0/80 | 0/80 | 6/80 |
| 锤子 | 0/80 | 6/80 | 4/80 |
| 容器 | 78/80 | 78/80 | 78/80 |
| 碗 | 54/80 | 54/80 | 56/80 |
| 盒子 | 80/80 | 80/80 | 78/80 |
| 杯子 | 74/80 | 74/80 | 65/80 |
| 犀牛模型 | 32/80 | 34/80 | 30/80 |
| 鼠标 | 0/16 | 0/16 | 0/16，另 0/10 |
| 剪刀 | 无候选 | 无候选 | 无候选 |

因此稀疏版在本轮总成功数较高，密集版对困难物体覆盖更广；密集版同时使盒子、杯子和犀牛退步。
飞机 2.5%、平底锅 7.5%、锤子 5%/7.5% 仍是低成功率，不称为稳定解决。
默认方法保持不变，两个模式均作为可选实验候选源。

平底锅 dense 候选 15 另已回放验证：抬升 0.2963 m、保持 2.0 s、contact_ratio=1，
未检测到不允许的穿透。真实截图/指标在 `graspmoe_validation/frypan_replay/`。

完整表、执行 CSV 和图在 `graspmoe_validation/comparison/`：

- `totals.csv`：共同预算、完整执行量、额外尝试分开记录。
- `per_seed_object.csv`、`object_summary.csv`：逐种子、逐物体结果。
- `candidate_coverage.csv`：候选生成与执行成功分开统计。
- `all_trials.csv`、`evaluation_setup.json`：原始执行行和配对设置核对。
- `comparison.png`：共同预算对照图。

下一步更值得审查真实指垫/TCP 的几何过滤近似及局部接触区域，而不是继续无条件增加候选密度。
现有几何检查不是完整碰撞网格和接触力学模型，地面/支撑条件的诊断只能解释已测试候选被拒的位置。
本轮复用了已有物体、点云与种子 1/2，是开发消融；没有证明独立新物体或新观察条件的泛化提升。
