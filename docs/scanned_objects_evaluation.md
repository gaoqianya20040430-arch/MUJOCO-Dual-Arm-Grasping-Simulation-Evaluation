# 扫描物体接入与首轮抓取仿真

日期：2026-12-11。环境：Windows、Python 3.14、MuJoCo 4.0.0。

本轮将 Google Scanned Objects 的三个真实扫描物体接入现有双 UR5 + Robotiq
五阶段评估流程。保留原始 OBJ、纹理、model.xml 和每物体 32 个凸分解碰撞网格，
另生成 object.xml 和 scene_gso_*.xml。原有几何替代模型与旧实验结果未覆盖。

## 结果

| 物体 | AABB 基线 | 视觉候选 | 视觉候选数量 |
|---|---:|---:|---:|
| 马克杯 gso_mug | 2/60 = 3.33% | 46/60 = 76.67% | 60 |
| 碗 gso_bowl | 8/60 = 13.33% | 22/60 = 36.67% | 60 |
| 鼠标 gso_mouse | 0/60 = 0% | 0/8 = 0% | 8 |

共完成 308 次候选评估、1540 条阶段记录；无 exception 失败。额外回放了杯子与碗
各一个成功候选，均再次通过。回放不计入上述成功率。

视觉方法在本轮的杯子、碗上有更高成功率。鼠标仅生成 8 对合格视觉候选，不能据此
断言此类物体不可抓取；其视觉失败为闭合阶段无法双侧接触 6 次、抬升中掉落 2 次。
碗的视觉失败：闭合接触不足 25 次，抬升掉落 6 次，抬升失去接触 5 次，保持失去接触 2 次。
杯子视觉失败：闭合单侧无接触 2 次，抬升掉落 1 次，抬升失去接触 10 次，保持失去接触 1 次。

![成功率](../dual_arm_example/results/scanned_objects/success_rates.png)

![成功抓取回放](../dual_arm_example/results/scanned_objects/successful_grasps.png)

## 实验条件与解释范围

- 使用扫描模型原尺寸，scale=1；视觉网格原始轴对齐尺寸约为：杯子 12.63×9.06×13.49 cm，
  碗 11.35×11.49×6.19 cm，鼠标 12.25×17.45×4.02 cm。尺寸按扫描资产而非产品规格计算。
- 各物体质量统一设为 0.20 kg，通过碰撞几何密度按比例调整；视觉几何质量为零。
  摩擦参数 `1.2 0.02 0.002`、condim=4。质量和摩擦是受控假设，并非实测。
- 目标抬升 0.30 m、保持 2 s。成功要求双臂建立接触，抬升至少 0.24 m、保持至少 1.9 s，
  且未触发接触丢失/掉落判据；不是“碰到物体就成功”。
- 保留现有 min-jerk 规划、相对位姿闭环和接触检查；enforce_reach=false，阶段 1/2 的通过
  不代表 TCP 已严格达到目标位姿。
- 固定 seed=0，repeat=1，qpos_noise=0；没有多随机种子或噪声鲁棒性实验。
- 视觉采用五视角 RGB-D 与仿真 segmentation mask，属于已知目标分割的仿真条件。
- 每物体最多请求 60 个候选；鼠标实际仅有 8 个，未复制或填充。AABB 完整运行 60 次。
  `matched_count_summary.csv` 另外以候选顺序取相同数量做对照：鼠标双方各 8 次，均 0 成功。
  因物体采样占比不同，不用两方法的全部样本总成功率直接比较优劣。
- 现有 AABB 采样使用各凸网格局部包围盒经旋转后的保守并集，范围可能大于真实表面；本轮保留
  该基线实现。落地检查另使用实际碰撞网格顶点，避免把保守包围盒误判为穿地。
- 本轮用于验证新扫描资产能否接入与执行，不能当作原 report 原始数据的复现。

## 文件与复现

代码及配置位于 `dual_arm_example/`：

- `config/scanned_objects.json`：上游文件名、大小和 Git blob SHA-1；105 个原始文件均校验通过。
- `assets/dual_arm_and_single_arm/objects/scanned/`：三套扫描资产、派生 XML、授权和来源。
- `assets/dual_arm_and_single_arm/scenes/scene_gso_{mug,bowl,mouse}.xml`：机器人与物体组合场景。
- `results/scanned_objects/`：完整运行配置、candidate/stage CSV、top5 JSON、视觉候选、点云、图像、
  统计表、Wilson 95% 区间、等数量子集统计、回放记录和稳定检查。

从 `dual_arm_example` 运行。复现实验请使用新的输出目录，以保留首轮记录：

```powershell
python tools/integrate_scanned_objects.py
python run_perception.py --scenes gso_mug gso_bowl gso_mouse --num-pairs 60 --figures --out results/scanned_replay/perception
python run_eval.py --method aabb --scenes gso_mug gso_bowl gso_mouse --num-candidates 60 --headless --seed 0 --out results/scanned_replay/aabb
python run_eval.py --method visual --scenes gso_mug gso_bowl gso_mouse --candidates-dir results/scanned_replay/perception --num-candidates 60 --headless --seed 0 --out results/scanned_replay/visual
```

打开交互窗口查看某个扫描物体：

```powershell
python run_eval.py --method visual --scenes gso_mug --candidates-dir results/scanned_objects/perception --num-candidates 5
```

现有首轮输出可重新汇总、回放：

```powershell
python tools/summarize_scanned_runs.py
python tools/replay_scanned_grasp.py
```

上游：https://github.com/kevinzakka/mujoco_scanned_objects 。
扫描资产：CC BY 4.0；原始 MJCF：MIT。数据集：Laura Downs et al.,
*Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items*, 2022。
