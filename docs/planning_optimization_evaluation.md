# 点对点轨迹规划优化：代码与对照仿真

日期：2026-12-11。已接入本地 Ruckig 时间参数化、Mink 距离避碰约束和执行前碰撞检查。
主要收益来自避碰约束；Ruckig 在本轮将相同成功候选的模拟执行时间缩短约 14%，但没有在所有物体上提高成功率。

## 固定候选对照结果

全部使用上一轮的同一批视觉候选：杯子 60、碗 60、鼠标 8。四种配置各评估 128 次，
共 512 次候选评估、2560 条阶段记录。未重新生成或挑选候选。

| 配置 | 杯子 | 碗 | 鼠标 |
|---|---:|---:|---:|
| 原 min-jerk，旁路记录碰撞 | 46/60，76.67% | 22/60，36.67% | 0/8 |
| Ruckig，旁路记录碰撞 | 45/60，75.00% | 26/60，43.33% | 0/8 |
| min-jerk + IK 避碰 + 碰撞拦截 | 46/60，76.67% | **49/60，81.67%** | 0/8 |
| Ruckig + IK 避碰 + 碰撞拦截 | **48/60，80.00%** | 46/60，76.67% | 0/8 |

![成功率对照](../dual_arm_example/results/scanned_objects/planning_comparison/success_comparison.png)

成功标准沿用此前实验：双臂建立接触，目标抬升 0.30 m、保持 2 s；实际抬升至少 0.24 m、
保持至少 1.9 s，期间未触发掉落或接触丢失判据。碰撞拦截组额外要求不触发碰撞失败。

原方法中，一些任务成功样本的中间动作仍包含不期望的碰撞。按“任务成功且所有离散检查点的
实际姿态与下一步命令姿态均未检出超过 1 mm 的不允许穿透”统计，原 min-jerk 的杯子为
7/60、碗为 5/60；加避碰与拦截后分别为 46/60、49/60。Ruckig + 避碰与拦截组的成功
样本分别为 48/60、46/60，均通过该离散检查。此处不是连续时间无碰撞保证。

鼠标的 8 个候选在两种避碰配置下均在 Stage2 被拦截，原因是下一步命令会导致指尖与地面
穿透；没有删除这些失败样本或绕过地面检查。

## 相同成功候选的耗时

为避免“更早失败所以看起来更快”，只比较两种配置下都成功的同一候选。统计为物理模拟
从该候选开始到结束的时间，包含 2 s 保持阶段；不是电脑运行耗时。

| 两种配置均开启避碰/拦截 | 共同成功数 | min-jerk | Ruckig | 时间变化 |
|---|---:|---:|---:|---:|
| 杯子 | 46 | 13.806 s | 11.869 s | **-14.03%** |
| 碗 | 45 | 12.716 s | 10.982 s | **-13.63%** |

选择建议：当前先用 `config/collision_aware.yaml` 作为稳定性对照；需要缩短动作时间时用
`config/ruckig_collision.yaml`。不根据这一个随机种子宣称某种方法普遍最优。

## 实现内容

- `bimanual_grasp/ruckig_profile.py`：本地 Ruckig 后端。优先使用已安装的 Python 包；
  本机实际使用从上游源码编译的 C++ 动态库与 ctypes 小接口，不调用云端 API，不静默退回 min-jerk。
- `bimanual_grasp/planning.py`：既有路线和 SLERP 姿态插值保留，用标量进度 s(t) 驱动每段。
  左右臂取共同段时长，较短轨迹只做时间拉伸；抬升仍规划同一物体参考系并保持双臂相对位姿任务。
- `bimanual_grasp/collision.py`：识别模型中启用的双臂碰撞几何，检查自碰撞、臂间碰撞及
  机器人与地面/支架/目标物体的非预期碰撞。允许抓取阶段的指尖-目标接触和同一夹爪指尖间接触。
- `SimContext` 可选添加 `mink.CollisionAvoidanceLimit`：5 mm 目标间距、60 mm 检测范围、gain=0.5。
  规划时将物体自由关节冻结，防止 IK 通过移动虚拟物体满足避碰约束。
- 每次发出 IK 关节命令前，在独立 `MjData` 中检查命令姿态；每控制步后也检查实际姿态。
  旁路审计不修改真实模拟的求解器状态。`reject` 模式遇到超过 1 mm 的不允许穿透即失败。
- 新增 candidate CSV 字段：`execution_time`、`collision_samples`、`predicted_collision_samples`、
  `max_collision_penetration`、`collision_pair`、`collision_pairs`。
- 原默认配置保持 `profile=minjerk`、碰撞功能关闭；新增两个显式配置以保留原实验可比性。

Ruckig 的当前限制为平移速度 0.35 m/s、加速度 1.5 m/s²、jerk 6 m/s³；角速度 1.5 rad/s、
角加速度 3 rad/s²、角 jerk 12 rad/s³。接近、抬升按已有 speed_scale 缩放。

## 复现

从 `dual_arm_example` 目录运行。当前 Windows 机器的可用解释器为：

```powershell
$py = 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe'
& $py tools/build_ruckig.py
& $py run_eval.py --config config/collision_aware.yaml --method visual --scenes gso_mug gso_bowl gso_mouse --candidates-dir results/scanned_objects/perception --num-candidates 60 --headless --seed 0 --out results/new_minjerk_collision
& $py run_eval.py --config config/ruckig_collision.yaml --method visual --scenes gso_mug gso_bowl gso_mouse --candidates-dir results/scanned_objects/perception --num-candidates 60 --headless --seed 0 --out results/new_ruckig_collision
```

查看窗口时去掉 `--headless`。编译脚本需要本机 MinGW g++；其他平台可安装官方 Ruckig Python 包。

完整对照输出位于 `dual_arm_example/results/scanned_objects/`：

| 组别 | 输出目录 |
|---|---|
| min-jerk 审计 | `planning_final_minjerk_audit/` |
| Ruckig 审计 | `planning_v2_ruckig_audit/` |
| min-jerk 避碰/拦截 | `planning_final_minjerk_avoid/` |
| Ruckig 避碰/拦截 | `planning_v2_ruckig_avoid/` |
| 汇总与逐候选配对 | `planning_comparison/` |

`tools/compare_planning_backends.py` 重新生成汇总。`experiment_manifest.json` 保留运行配置、
依赖版本及候选 NPZ 的 SHA-256。`summary.csv` 为逐物体指标；`paired_success_times.csv` 为
共同成功候选的时间比较；`failures.csv` 为失败原因；`paired_trials.csv` 为 512 次完整记录。

测试：原有 13 项检查和新增 8 项检查全部通过；新增检查包含进度速度/加速度/jerk 上限、
双臂同步、碰撞接触允许规则、命令在污染真实状态前被拒绝、旁路审计不改变求解器状态、
自由物体不能被 IK 虚构移动，以及默认抬升轨迹的逐点回归。原 min-jerk 审计组逐候选的
成功/失败标签与上一轮原始实验完全一致。

## 边界与后续方向

本轮 Ruckig 优化的是既定 Cartesian 路线的标量时间进度，**没有实现 12 关节全局路径搜索，
也不保证经过 IK 后各关节的加速度和 jerk 上限**。IK 避碰是局部线性化约束；碰撞拦截会拒绝
不安全命令，不会自动找到新的全局绕行路线。

碰撞检查依赖现有模型启用的碰撞几何及排除规则，视觉专用几何不自动变为碰撞几何；按 60 Hz
控制节点检查，未做连续扫掠体检测。成功率来自单种子、无关节噪声、固定物理参数的仿真，
三个扫描物体均采用此前假设质量 0.20 kg 与摩擦参数，不能视为真实机器人的性能保证。

下一步若要进一步处理复杂绕障，应在预抓取阶段加入关节空间路径搜索，再进行时间参数化；
鼠标的低位抓取还需要改变候选方向、夹爪与地面的几何关系或操作方式。

## 上游与环境

- Ruckig： https://github.com/pantor/ruckig ，MIT，固定源码提交
  `4b30fdc917360740092b6a07baa263876d9ba15d`。
- 源码位于 `third_party/ruckig/`，原始核心文件的 Git blob SHA-1 全部校验通过；
  `bridge.cpp` 是本项目增加的本地接口。云端客户端源码未包含。
- 本机验证版本：MuJoCo 4.0.0、Mink 1.4.0、DAQP 0.11.0、NumPy 2.5.3。
