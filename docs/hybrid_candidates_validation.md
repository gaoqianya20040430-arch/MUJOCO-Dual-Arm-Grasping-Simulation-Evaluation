# 规则与网络候选融合：共享初始扰动对照

本轮实现两项独立改动：候选来源融合、碰撞风险软排序。默认方法不变。
策略在查看本轮最终结果前确定，不按物体名称或已有成功标签选择来源。

## 固定策略

- 来源：已保存的规则候选与 GraspGen-X 候选，不重新训练、不重新运行网络。
- 去重：左右 TCP 均在 3 mm 内且姿态差均小于 5 度时合并，保留所有来源索引；代表姿态优先保留规则来源。
- 配额：按“规则、规则、规则、网络”循环，每物体最多执行 40 对。某来源不足时另一来源补齐。
- 不直接比较规则启发式分数和网络置信度，只沿用各来源内部原有排序。
- 软风险：在各来源内部优先 clear，其次 closing_grid 风险，最后 open_approach 风险；同风险层内保留原排名。
- 无风险候选并非已证明无碰撞；评分只使用已有 4 个指垫 box 的理想 FK 检查。
- 所有风险层都保留在 NPZ 中，不因筛选直接删除；40 对预算之外作为备用。预算限制仍可能排除有效抓取。
- 规则与网络 pair 只做并集，没有将两个来源的 single grasp 重新交叉配对，也没有做姿态修复。

这恢复了网络没有双臂候选时的规则候选，例如盒子、飞机、鼠标；剪刀两种来源都无候选，仍为空。
两份已保存来源文件的完整并集共 467 对，每种融合策略选前 328 对作为各物体本轮执行预算；保留 139 对备用。
这不包含已经被各来源上游采样、过滤、40 对导出上限排除的候选。
有候选的物体 9/10，和规则方法一致，高于此前纯网络的 6/10。

## 对照设计

三组分别为原规则方法、固定配额融合、固定配额融合加软风险排序。
每组在种子 1、2 下执行，每物体每种子最多 40 对；鼠标只有 8 对，剪刀 0 对。
因此每组共 656 次试验，三组共 1,968 次。

种子控制的是**机器人初始关节扰动**，std=0.005 rad，约 0.286 度。
每个 scene/seed/repeat 使用同一扰动向量，跨候选、跨方法共享，不受候选次序影响。
采用稳定 SHA256(scene, seed, repeat) 生成随机种子，避免 Python 进程 hash 随机化。
完整积分状态恢复开启，保留运行阶段的避碰与碰撞拒绝。

这是已有物体、已有感知点云上的两个新执行初始条件；不是新物体、新点云或视觉噪声测试。
候选共享同一初始条件，试验并非 1,968 个独立随机场景；不能据此给出独立 Bernoulli 样本的显著性结论。
规则基线也必须以同一新配置重跑，不能与旧的 seed=0、无扰动结果直接比较。

## 文件与复现

代码：`bimanual_grasp/perception/hybrid.py`、`tools/build_hybrid_candidates.py`、
`tools/summarize_hybrid.py`。配置：`config/hybrid_eval.yaml`。
`sampling.noise_mode=scene_repeat` 是可选行为，默认仍是原来的 sequence。

在仓库根目录运行，使用新的输出目录：

```powershell
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/tools/build_hybrid_candidates.py --out dual_arm_example/results/scanned_objects/new_hybrid_balanced
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/tools/build_hybrid_candidates.py --soft-risk --out dual_arm_example/results/scanned_objects/new_hybrid_soft
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/run_eval.py --config dual_arm_example/config/hybrid_eval.yaml --method visual --scenes 'gso_*' --candidates-dir dual_arm_example/results/scanned_objects/new_hybrid_soft --num-candidates 40 --seed 1 --headless --out dual_arm_example/results/scanned_objects/new_hybrid_soft_seed1
```

候选：`results/scanned_objects/hybrid_balanced/` 与 `hybrid_soft/`。
各候选 NPZ 的 meta.hybrid.provenance 记录源索引、风险层、原排名，文件 hash 记录输入。
执行数据位于 `results/scanned_objects/hybrid_validation/{rule,balanced,soft}_seed{1,2}/`。
最终汇总用 `python dual_arm_example/tools/summarize_hybrid.py`，生成逐种子/物体 CSV、
总表、所有试验、共享扰动向量及比较图。

## 验证

`tests/test_hybrid.py` 3 项已通过：来源配额/去重/缺失来源补齐、软风险不删除候选、扰动与方法/次序无关。
既有 core 13 项与完整积分状态恢复测试也通过。脚本在已有候选输出目录上拒绝覆盖。
实际 10 物体候选池身份核对见 `hybrid_validation/pool_audit.json`：两种融合排序保留相同的完整候选集合。
坐标导入/导出的往返浮点误差最大约 3.7e-15；没有设计上的姿态修复。

## 最终结果

全部 1,968 次执行、9,840 个阶段记录通过汇总核验，无未处理异常；成功试验均通过相同的碰撞、抬升和保持标准。
每个方法都是 656 次，覆盖相同的 10 物体与两个初始条件，不再比较不同候选分母。

| 方法 | 成功 / 执行 | 成功率 | 碰撞失败 |
|---|---:|---:|---:|
| 规则 | 301/656 | 45.88% | 283 |
| 固定 3:1 融合 | 287/656 | 43.75% | 291 |
| 融合 + 风险软排序 | 318/656 | 48.48% | 260 |

相对规则，融合加软排序多成功 17 次，提高 2.59 个百分点，碰撞失败减少 23 次。
种子 1 为规则 151/328、融合 144/328、软排序 159/328；种子 2 为 150/328、143/328、159/328。
简单融合在本轮下降，不能仅因为加入预训练网络就认为结果会改善。

按物体合并两个种子，每物体最多 80 次：

| 物体 | 规则成功数 | 简单融合成功数 | 软排序融合成功数 |
|---|---:|---:|---:|
| 容器 | 70/80 | 72/80 | 78/80 |
| 碗 | 64/80 | 54/80 | 54/80 |
| 盒子 | 80/80 | 80/80 | 80/80 |
| 杯子 | 65/80 | 57/80 | 74/80 |
| 犀牛模型 | 22/80 | 24/80 | 32/80 |
| 飞机、平底锅、锤子 | 各 0/80 | 各 0/80 | 各 0/80 |
| 鼠标 | 0/16 | 0/16 | 0/16 |
| 剪刀 | 无候选 | 无候选 | 无候选 |

有候选 9/10、有成功 5/10，三种方法一致。软排序的收益集中在容器、杯子、犀牛，碗反而下降。
没有解决困难物体，也没有扩大相对规则基线的成功覆盖面。默认仍保留规则方法，融合模式作为可选实验路径。

两种融合各有 548 个来自规则来源的保留执行，与相同 seed/scene 下原规则候选的成功标签逐个对应，
**标签变化均为 0**，详见 `comparison/retained_rule_audit.csv`。
这一核对支持本轮收益来自候选选择，而非执行顺序或相同候选的状态串扰。
每种融合执行的网络来源候选都是 108 次；简单融合成功 44 次，软排序成功 50 次。
因此增益不能全部归因于网络本身，也包含规则来源中更有效的预算分配。

最终文件在 `results/scanned_objects/hybrid_validation/comparison/`：

- `totals.csv`、`per_seed_object.csv`、`object_summary.csv`：总量、逐种子和逐物体结果。
- `all_trials.csv`：全部 1,968 次执行。
- `initial_joint_perturbations.json`：20 个 scene/seed 初始扰动向量及单位、关节顺序。
- `comparison.png`：相同预算的成功数和成功率图。

只有两个新初始扰动条件且物体/点云已见，没有做新物体或视觉扰动验证。上述 2.59 个百分点是本轮观测差异，
不作为统计显著性或泛化保证。后续应优先补强碗及扁平/细长物体的候选生成，而不是继续依据这两个种子调配额。
