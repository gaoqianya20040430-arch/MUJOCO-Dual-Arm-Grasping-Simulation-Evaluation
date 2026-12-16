# 双臂候选碰撞预筛选

本次新增可选的 `--pair-screen`，默认感知和评估配置不变。
筛选不读取物体名称、仿真成功标签或接触结果；只使用候选 TCP 姿态、点云估计开口、机器人几何与运动先验。

## 检查方法与边界

`perception/pair_collision.py` 从 MuJoCo XML 的两只夹爪提取 4 个已启用碰撞的 box 指垫，
在每只夹爪自己的 TCP 坐标系建立 FK 模板。沿用 XML 的联动比例：
outer/inner knuckle=theta、inner finger=-theta/1.1。两边独立闭合状态均参与检查。

- 预抓取至抓取：固定姿态、同步直线移动，使用 OBB 的 15 轴分离轴测试及时间区间求交，
  检查整个平移区间，而非只检查端点。
- 闭合：9 个 FK 样本，theta=0..0.8 rad；左右样本做笛卡尔积，允许两只电机进度不同。
- `full` 模式一直检查完全闭合；这会包含被物体阻挡、不可能实际到达的姿态。
- `estimated_width` 模式使用 sensed opening 减去原几何采样器两侧各 3 mm 的宽度余量，
  截断至第一个达到/越过估计接触间距的 FK 样本。它是接触停止的近似，没有取消执行碰撞检查。
- SAT 各轴使用 1 mm 额外间隙；这不是精确欧氏距离。

筛选在配对排序/多样性抑制之前执行，可以让其他几何兼容的候选补位。
**检查只覆盖已有碰撞指垫，不覆盖手臂、视觉专用掌部、物体、早期绕行、执行误差或闭合旋转样本之间的运动。**
执行阶段的 Mink 避碰、command rejection 和实际接触审计继续保留。
即使理想 FK 姿态被筛掉，实际控制器也可能通过避碰或跟踪偏差成功执行，因此误删必须单独统计。

## 杯子：固定原始 100 个网络预测的开发对照

输入来自 `graspgenx_cup_local/response_scene_gso_mug.npz`，不重新运行网络，不改变 single score。
3 组执行均使用原 Python 3.14、MuJoCo 4.0、`collision_aware.yaml`、seed=0。

| 配对方式 | 执行候选 | 成功 | 成功率 | 双夹爪碰撞失败 | 原 15 个成功候选被预筛选拒绝 |
|---|---:|---:|---:|---:|---:|
| 原网络配对 | 29 | 15 | 51.7% | 11 | 0 |
| 全闭合预筛选 | 14 | 10 | 71.4% | 0 | 5 |
| 感知宽度截断预筛选 | 16 | 12 | 75.0% | 0 | 3 |

宽度截断方案保留了 15 个原候选，其中 12 个原本成功，保留候选的成功标签全部一致。
另补位 1 个不在原 29 个候选中的候选；该候选未成功。
原先 11 个碰撞失败全部被提前筛掉，但仍误删 3 个原本成功的候选。
所以它减少了无效仿真和碰撞，提高了条件成功率，**没有增加可用成功抓取的绝对数量**。
也仍低于原规则方法的杯子 32/40=80%，不能据此替换默认方法。

这是开发集观察：不能将这里的条件成功率作为独立验证结果。
原始响应和筛选结果的物体点云 SHA256 相同；详细候选身份对应见：

- `results/scanned_objects/graspgenx_pair_screen_comparison/candidate_retention.csv`：全闭合方案。
- `results/scanned_objects/graspgenx_width_screen_comparison/candidate_retention.csv`：宽度截断方案。
- 同目录 `comparison.json`：误删成功数、提前拦截碰撞数、补位数与保留标签变化。

## 复现

仓库根目录运行；输出目录必须没有已有候选文件。

```powershell
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/tools/run_graspgenx.py --mode import --responses dual_arm_example/results/scanned_objects/graspgenx_cup_local --scenes scene_gso_mug --pair-screen --closing-policy estimated_width --out dual_arm_example/results/scanned_objects/new_pair_screen
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/run_eval.py --config dual_arm_example/config/collision_aware.yaml --method visual --scenes gso_mug --candidates-dir dual_arm_example/results/scanned_objects/new_pair_screen --num-candidates 40 --seed 0 --headless --out dual_arm_example/results/scanned_objects/new_pair_screen_eval
```

关闭 `--pair-screen` 可恢复原来的配对；网络推理和离线导入均支持这个选项。
`pairing.py` 的默认路径不应用新过滤，规则方法的行为保持不变。

## 验证

`tests/test_pair_collision.py` 5 项通过：

1. 两端均无碰撞但中间相交的平移场景。
2. 80 组随机旋转/位置下与 MuJoCo box narrow phase 的相交结果一致。
3. 1 mm 间隙与共同刚体变换不变性。
4. 真实左右 FK 模板、重合/远离姿态，以及按感知宽度截断闭合范围。
5. 可选过滤不改变默认配对顺序，并正确处理候选全部被拒绝的情况。

既有 core 13 项、GraspGen-X bridge 5 项也通过。

## 评估状态恢复

首轮全物体试验出现 1 个保留候选的标签变化，而它的所有姿态/宽度/分数字段逐位相同。
检查发现旧 `save_state/load_state` 仅保存 `mjSTATE_FULLPHYSICS`，没有恢复求解器的
`qacc_warmstart`。为控制候选顺序的影响，新增 `run.restore_integration_state=true`，
使用 `mjSTATE_INTEGRATION` 保存/恢复完整积分状态。旧默认保持 false，以便保留既有运行配置的语义。

`tests/test_integration_restore.py` 已验证：恢复 warm-start 向量；经过 30 步不相关动态后，
恢复同一快照再前进一步，qpos/qvel 与原先下一步逐位一致。
新的 `config/pair_screen_eval.yaml` 与原 collision-aware 执行参数一致，仅开启完整积分状态恢复。
后续配对对照使用该配置，并同时重跑规则、网络原配对、网络筛选三组。
首轮结果保留供追溯，不把它与完整状态恢复后的结果混为一组。

## 十物体：完整积分状态恢复后的配对对照

每个物体一次生成 100 个网络姿态（Torch/NumPy/Python seed=0），模型只运行一次；
原配对与筛选配对从相同响应离线导入，均在同一 Python 3.14 / NumPy 环境处理，最多选择 40 对。
全部执行使用 `pair_screen_eval.yaml`，保持质量、接触、抬升、保持、碰撞阈值一致。

| 物体 | 网络原配对成功/试验 | 宽度截断筛选成功/试验 |
|---|---:|---:|
| 飞机 | 无候选 | 无候选 |
| 护发产品容器 | 39/40 | 39/40 |
| 碗 | 8/40 | 12/38 |
| 盒子 | 无候选 | 无候选 |
| 平底锅 | 0/4 | 0/4 |
| 锤子 | 0/10 | 0/10 |
| 鼠标 | 无候选 | 无候选 |
| 杯子 | 15/29 | 12/16 |
| 犀牛模型 | 7/16 | 7/13 |
| 剪刀 | 无候选 | 无候选 |
| **合计** | **69/139，49.6%** | **70/121，57.9%** |

全类型碰撞失败从 62 次降到 36 次；有候选的物体保持 6/10，有成功的物体保持 4/10。
同配置完整状态恢复重跑的规则方法为 149/328，45.4%，有候选 9/10、有成功 5/10。
两类方法的候选预算分布不同：网络对盒子没有候选，规则对盒子 40/40 成功。
因此不能用 57.9% 对 45.4% 宣称网络整体优于规则；实际成功数和覆盖面仍是规则方法更高。
所以主要收益是减少碰撞和无效尝试；成功数仅增加 1，没有扩大成功覆盖面。
逐候选审计中，筛选直接拒绝了 5 个原本成功的候选（碗 2、杯子 3），重新做多样性选择又未保留
1 个碗的成功候选。最终保留 63 个原成功候选，18 个补位候选中有 7 个成功，合计 70。
这不是对每个原候选都单调改善，也不表示误删问题已经解决。
碗通过几何筛选前置到多样性抑制之前，引入了不同候选；不能把它解释为原抓取姿态本身执行得更好了。
飞机、鼠标的瓶颈包含配对/可达性；盒子、剪刀在 single 几何过滤后即无候选。
平底锅和锤子虽有候选，仍未成功。当前网络方法不能替代规则方法的物体覆盖能力。

完整状态恢复后，6 个非空物体的所有保留候选成功标签一致（0 次变化）。
之前首轮的一个标签变化不再出现；仍不据此保证跨平台逐位确定性。

最终文件：

- `results/scanned_objects/graspgenx_expanded_raw/`：10 个物体的真实模型响应和权重 provenance。
- `graspgenx_expanded_control/` 与 `graspgenx_expanded_screened/`：同一运行环境离线转换的两组候选。
- `graspgenx_repro_control_eval/`、`graspgenx_repro_screened_eval/`：最终配对执行数据。
- `graspgenx_repro_rule_eval/`：同完整状态恢复配置重跑的规则方法。
- `graspgenx_repro_comparison/`：最终表、图、运行配置核对、逐候选保留/误删明细。

首轮 `graspgenx_expanded_*_eval/` 仍是旧状态恢复语义，不能与最终结果混用。
其中 `graspgenx_expanded_raw_eval/ABORTED.json` 标记了中止的初始运行，不参与汇总。
这些都是已见物体、固定场景和开发种子的试验；没有噪声/新物体验证，不能宣称泛化提升。

最终表/图可重新生成（仓库根目录）：

```powershell
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/tools/summarize_graspgenx_screen.py --raw-run dual_arm_example/results/scanned_objects/graspgenx_repro_control_eval --screened-run dual_arm_example/results/scanned_objects/graspgenx_repro_screened_eval --rule-run dual_arm_example/results/scanned_objects/graspgenx_repro_rule_eval --out dual_arm_example/results/scanned_objects/graspgenx_repro_comparison
```
