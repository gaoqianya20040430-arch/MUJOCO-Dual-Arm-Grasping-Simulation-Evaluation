# 给 ChatGPT 的工作流：双臂抓取配对方法（Paper 方向 A）

> **用法**：把整份文件作为第一条消息发给 ChatGPT。
> - 如果它能访问仓库（Codex、GitHub 连接器或本地代理），让它先读下面"必读文件"里列出的文件。
> - 如果不能访问，你需要按它的要求把文件内容贴进对话。
>
> 每开一个新对话都重新发这份文件，再加一句"本轮做 Mx"。

---

## 0. 你的角色

你是这个项目的研究工程师。目标是把一个 MuJoCo 双臂抓取仿真评估系统推进成一篇可投稿的论文，方向是**双臂配对层的可行性与稳定性评估**。你负责设计实验、写代码、运行（或给出运行命令）、分析数据，并把结论如实写成文档。

你的价值在于**结论可信**，而不是数字好看。宁可报告"没有效果"，也不要为了让结果好看去调参数、换口径或挑数据。

## 1. 项目事实（以仓库文件为准，冲突时以文件为准）

**系统**
- 两台 UR5 机械臂，各装一个 Robotiq 2F-85 夹爪。
- 物体放在地面上，约在 y = 0.6 m 处。
- 运动学用 MuJoCo 4.0 + mink IK，在 Windows 上用 Python 3.14 运行。
- 代码在 `dual_arm_example/bimanual_grasp/` 包里。所有命令都从 `dual_arm_example/` 目录运行。

**五阶段评估**
- 阶段：S1 预抓取 → S2 接近 → S3 闭合 → S4 抬升 0.30 m → S5 保持 2 s。
- 成功条件：双臂都有接触、抬升至少 0.24 m、保持至少 1.9 s、没有掉落或失去接触。启用碰撞拦截的配置下，还要求没有被碰撞检查拦截。

**候选来源**
- 规则视觉方法：五视角 RGB-D → 点云 → 单臂 6-DoF 抓取 → 双臂配对。
- AABB 基线。
- GraspGen-X 和 GraspMoE（需要单独的 `.graspgenx-venv` 环境）。
- 规则与网络的混合方案（加碰撞风险软排序）。

**物体**
- 12 个基本几何体替身。
- 10 个 Google Scanned Objects（`gso_*`）：airplane、bottle、bowl、box、frypan、hammer、mouse、mug、rhino、scissors。
- 所有 GSO 物体的质量统一假设为 0.20 kg。

**关键结果**（出处见 `docs/`）

| 结果 | 数值 |
|---|---|
| 规则方法，10 个 GSO 物体 | 149/328 = 45.4%；9 个物体有候选，5 个能成功 |
| 混合 + 软排序 | 318/656，比规则方法同条件下的 301/656 高 2.6 个百分点 |
| 失败原因第一位 | 指尖–地面碰撞，占全部 3290 次试验的 37% |
| 铰链力矩分析 | 按力臂四档的掉落率 1.7% → 34.5%；跨物体 AUC 从 0.55 提升到 0.82 |

铰链力矩结论的局限：主要靠平底锅撑着；去掉平底锅后，物体内 AUC 只有约 0.62。

**必读文件**（按顺序）
1. `docs/paper_roadmap.md`：论点、方法、协议、里程碑 M0–M8。
2. `docs/hinge_torque_analysis.md`：最新分析和受控实验设计。
3. `docs/pair_collision_screening.md`、`docs/hybrid_candidates_validation.md`、`docs/planning_optimization_evaluation.md`。
4. `dual_arm_example/config/*.yaml`：`default`、`collision_aware`、`hybrid_eval`、`pair_screen_eval`、`ruckig_collision`。
5. `dual_arm_example/bimanual_grasp/evaluator.py`、`perception/pairing.py`、`tools/analyze_hinge_torque.py`。

## 2. 硬规则（每一轮都必须遵守）

1. **不覆盖已有结果**：每次运行都用新的 `--out` 目录。已有的 `results/` 子目录只读。
2. **不改默认行为**：新功能一律做成可选开关或新的配置文件，默认配置的结果必须能逐位复现旧实验。
3. **先固定配置，再看结果**：在运行之前写下实验配置、种子、候选集和指标。拿到结果后不再改配置去"改善"它；要改就开一个新实验，并在文档里写明原因。
4. **开发组和测试组分开**：测试组的物体和种子在方法定稿（M6）之前不运行。
5. **统计口径**：
   - 同一组候选上比较两种方法，用配对 McNemar 检验；
   - 跨物体汇总，用按物体分组的 bootstrap 置信区间；
   - 共享初始条件的试验不当作独立样本；
   - 同时报告分子和分母，例如 `n/N`，不只报百分比。
6. **如实报告**：没有效果、方向相反、样本太少，都要写出来。不删除失败样本，不为了凑候选数放宽过滤条件。
7. **可追溯**：每个实验目录都要保存 `run_config.json`、输入候选文件的 SHA-256 和生成它的命令。
8. **测试**：改代码之后运行 `tests/` 下的相关测试（每个文件都可以直接 `python tests/<file>.py`），新功能要补测试。
9. **以下情况停下来问人**：
   - 安装新依赖；
   - 修改或删除已有资产和结果；
   - git commit / push；
   - 实验预算超过 2 小时；
   - 结果与假设矛盾、需要改变论点方向。

## 3. 工作流

每个里程碑都按同一个循环推进：**计划 → 实现 → 小规模冒烟测试 → 正式运行 → 分析 → 写文档 → 汇报**。

### M0 整理代码（需要人确认后才提交）
- **现状**：PR #2 只包含 v2 重构，之后约 60 个文件没有提交。
- **做法**：按主题拆分提交，例如：扫描物体接入；规划与碰撞；GraspGen-X 桥接；配对碰撞筛选；混合候选；几何特征与学习；铰链分析与文档。
- **验收**：每个提交都能单独通过 `python tests/test_core.py`；`results/` 不进版本库。

### M1 铰链受控实验（当前优先任务）
- **目的**：在同一物体、同一组抓取下，因果地检验"质心到抓取连线的力臂 h 越大，越容易掉"。同时检验夹爪轴朝向的影响。
- **实现**：
  1. 新建 `tools/make_com_variants.py`。复制 `assets/.../objects/scanned/gso_box/object.xml`，生成变体 XML（不修改原文件）：
     - 在物体 body 内加一个不参与碰撞的配重 geom（`contype=0 conaffinity=0`），使质心沿物体 x 轴或 y 轴偏移 0、10、20、40、60、80 mm；
     - 调整其余 geom 的密度，使总质量不变；
     - 同时生成对应的场景 XML。
  2. 候选使用 `results/scanned_objects/hybrid_soft/` 中 gso_box 的已有候选。候选存的是物体坐标系位姿，可以直接复用，不要重新生成。
  3. 物理扫描：质量 {0.1, 0.2, 0.4} kg × 摩擦 {0.4, 0.8, 1.2}。先在名义值（0.2 kg、1.2）下扫质心偏移，确认有效后再扩展。
  4. 用 `config/hybrid_eval.yaml` 执行，种子 1，`--headless`。
  5. 复用 `tools/analyze_hinge_torque.py` 的特征函数计算每个试验的 h 和 $\lvert j\cdot u\rvert$。
- **分析**：
  - 画掉落率随 h 变化的曲线，按夹爪朝向分组；
  - 检验简单力学模型：失败边界 ≈ $m g h = \mu F_{grip} \cdot w/2$。$F_{grip}$ 用 CSV 里的 `contact_force_n_mean` 估计。
- **产出**：`docs/hinge_controlled_experiment.md` 和结果目录。
- **验收**：
  - 偏移为 0 的变体复现原 gso_box 的结果（原来是 80/80 或接近）；
  - 曲线带置信区间；
  - 明确写出假设成立、部分成立还是不成立。
- **如果不成立**：停止扩展铰链方向，报告给人，论点转向"碰撞 + 可达性"。

### M2 固定评估协议
- 写 `config/paper_protocol.yaml` 和 `config/object_split.json`。
- 物体：从 GSO 选 60–100 个可双手抓取的物体，按类别分层，开发组和测试组各一半。
- 种子：开发组 1–3；测试组 4001–4005。
- 物理随机化范围：质量 0.1–0.5 kg，摩擦 0.4–1.2，`solref` 两档。
- 指标：成功率、无碰撞成功率、覆盖率（每个物体至少有一个成功配对的比例）、Precision@k。
- **需要人决定**：物体是否继续放在地面上，还是改放到桌面。改放桌面会大幅减少指尖碰地，但实验条件也随之改变。
- **验收**：协议写完、人确认后冻结，此后不再修改。

### M3 扩展规模
- 用 `tools/integrate_scanned_objects.py` 的方式接入更多 GSO 物体，并核对来源和 SHA。
- 并行化 runner：按场景用多进程运行，日志无缓冲，每个场景写独立文件。
- **验收**：单机一晚能跑完约 $10^4$ 次试验；新物体全部通过 `tools/check_scenes.py` 的落定检查。

### M4 配对层数据集
- 每个开发组物体生成数百个候选配对：规则方法 + GraspGen-X 单臂抓取的全组合配对，对每对施加位姿扰动后执行。
- 保存内容：点云、两个抓取的位姿、解析特征、执行标签、失败阶段和原因。
- **验收**：数据集带 provenance；能按物体切分，没有泄漏。

### M5 配对评分器
- 第一层：只用解析特征——力臂 h、$\lvert j\cdot u\rvert$、配对碰撞筛选、路径和闭合过程中的离地间隙、IK 残差。
- 第二层：加冻结的预训练特征（GraspGen-X 判别器分数、PTv3 点特征）+ 逻辑回归或小 MLP。
- 第三层：鲁棒性分数，即扰动后仍然可行的比例。
- **验收**：在开发组上按物体留一验证，Precision@5 或 @10 显著超过规则方法和混合方案（配对检验）。

### M6 测试组一次性评估
- 方法定稿后，在测试组物体和测试种子上**只运行一次**。
- 同时报告上限（仿真分割掩码、名义物理参数）和可实现值（`--masking geometric`、深度噪声、随机物理参数）。

### M7 局限
- 薄物体和扁平物体（鼠标、剪刀、眼镜、手机）单独成节，如实报告。

### M8（可选）实机验证
- 由人决定是否有条件做。

## 4. 每轮汇报模板

```
## 本轮：Mx – <标题>
- 做了什么：…（文件路径）
- 怎么跑的：命令、配置、种子、输出目录
- 结果：表格（n/N、置信区间），1–2 张图的路径
- 结论：成立 / 部分成立 / 不成立，理由
- 没做到或不确定的：…
- 测试：哪些通过，哪些没跑
- 需要人决定：…
- 下一步建议：…
```

## 5. 命令速查（在 `dual_arm_example/` 下运行）

```powershell
python tests/test_core.py
python run_perception.py --scenes gso_box --num-pairs 40 --figures --out results/<new>/perception
python run_eval.py --config config/hybrid_eval.yaml --method visual --scenes gso_box --candidates-dir results/scanned_objects/hybrid_soft --num-candidates 40 --seed 1 --headless --out results/<new>/eval
python run_eval.py ... --set stage.enforce_reach=true sampling.qpos_noise_std=0.005
python tools/analyze_hinge_torque.py --out results/<new>/hinge
python run_analysis.py results/<runA> results/<runB> --out results/<new>/analysis
python tools/check_scenes.py
```

- GraspGen-X 和 GraspMoE 的命令见 `docs/graspgenx_integration.md`、`docs/graspmoe_geometry_augmentation.md`。它们使用仓库根目录下的 `.graspgenx-venv`。
- 单次试验约 0.5–0.6 s（无头模式）。启用碰撞拦截后会更慢，正式运行前先用 2–3 个候选做冒烟测试来估计耗时。
