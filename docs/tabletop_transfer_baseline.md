# M2 先导：桌面场景资格检查与候选迁移基线

## 范围与运行前冻结

用户已选择改为桌面并重新建立基线。本轮先用现有 10 个已见开发物体建立 **候选迁移基线**：复用 hybrid_soft 的 object-frame 抓取，重定位到桌面静置姿态，不重新感知、生成候选或训练几何模型。完整 M2 的 80 个物体和开发/测试划分仍未完成，本轮不是正式未见测试。

台面高 **0.20 m**，板面 **0.80×0.70 m**、厚 0.04 m，中心 (x=0,y=0.65)m，另有四个静态腿。该低台面根据原初始 TCP 高约 0.272 m 选择，避免另改机械臂初始姿态；并不把它称作普通人类工作桌高度。机器人、原碰撞网格、物体质量/惯量/摩擦、自由度和所有旧资产保持不变。物体初始世界 z 只提高 0.20 m；桌面接触参数复制原 ground，有限板面与平面接触流形仍可能不同。

新 `tools/make_tabletop_scenes.py` 在新目录复制 XML 并使用原 mesh/texture 的绝对引用。原场景不改。先写 `run_config.json`，登记参数、输入/候选/代码 SHA256、生成命令与资格条件，再生成和检查场景。

资格门槛固定为：初始和静置后的机器人—桌面间隙≥2 mm；物体有桌面支撑，真实碰撞网格底部离台面≤3 mm；物体整个 footprint 距桌边≥5 mm；静置线速度≤0.01 m/s、角速度≤0.05 rad/s。所有物体通过后才能运行抓取。检查用 mesh 顶点，不用过于保守的旋转 AABB 代替真实支撑高度。

10/10 场景通过，机器人—桌面最小间隙约 37 mm。第一次几何目录 `results/tabletop_geometry_v1/` 在序列化 NumPy bool 时失败，未进行抓取；只修正 JSON 布尔类型，在全新 `results/tabletop_geometry_v2/` 成功生成完整 manifest，旧目录保留。

## 桌面执行协议

新 `tools/run_tabletop_baseline.py` 为独立入口，默认旧 runner/config 不变；要求已继承 PowerShell telemetry opt-out，并在导入仿真依赖前启用已有 Python 网络/子进程 guard。

- 执行器仍用 `pair_feasibility_eval.yaml` 的 strict reach、原 minjerk/碰撞拒绝/碰撞规避、完整状态恢复、0.005 rad 初始关节噪声；开发 seed=1，repeat=0。
- 每物体原候选前 min(40,N) 个，共 328 个，剪刀无候选仍计物体覆盖和固定预算。object-frame 重定位到新静置位姿，无筛样/补位。
- 先保存全物体预演表和预测 SHA256 checkpoint，再执行全部候选，包含预演拒绝者。预演 IK 失败作为预测失败保留；环境/网络保护错误导致中止，不能冒充物理失败。执行中的正常 IK/接近/碰撞失败全部保留。
- 主目标：建立新桌面任务的物理成功 n/N、失败阶段、碰撞/掉落和物体覆盖率。
- 辅比较：原顺序、pads、reach_gate、combined_gate 的固定预算 P@5/P@10；V2 始终保留组内原 ID，不按残差重排。缺候选预算槽计为未成功槽位，不计作实际试验。
- 按物体聚类、5000 次 bootstrap（seed=0），不把共享一次初始化的候选当成独立环境。联合门控仍需 P@5 差 CI 下界>0 且 P@10 不下降才算通过当前开发先导的支持门槛。
- ground 结果不混入桌面汇总；环境变化带来的成功数变化不称作方法改进。不得挑最优物体或放宽阈值。
- 冒烟为 box、mug、bowl 各原前三个候选，共 9 次，单独目录，不计正式统计。
- 预测耗时外加执行的预算远低于两小时；工具另有预测预算门槛。不运行测试物体/种子、不安装新依赖、不提交 Git。

## 命令与输出

从 `dual_arm_example/` 运行，本机解释器为 `C:\Users\gaoqi\AppData\Local\Python\bin\python.exe`：

```powershell
python tests/test_tabletop_scenes.py -v
python tools/make_tabletop_scenes.py --out results/tabletop_geometry_v2
python tools/run_tabletop_baseline.py --geometry results/tabletop_geometry_v2/manifest.json --smoke --out results/tabletop_baseline_v1_smoke
python tools/run_tabletop_baseline.py --geometry results/tabletop_geometry_v2/manifest.json --out results/tabletop_baseline_v1_seed1
```

这些目录已创建后不能复用，需要新的 `--out`。输入候选文件、源资产和历史 ground 结果只读。

## 正式结果：桌面迁移基线已建立

正式输出：`results/tabletop_baseline_v1_seed1/`；分析：`results/tabletop_baseline_v1_analysis/`。328 次正式执行约 472 秒，9 次 smoke 不计入正式数字。全部预测先于执行保存，源文件/代码/候选/生成 XML/checkpoint 哈希及 object-frame 坐标一致性均通过核验。

**成功 132/328 = 40.2%，按物体聚类的 95% CI 为 16.5%–64.9%。** 有候选物体 9/10，有成功物体 6/10。实际候选表 328 行，阶段表 1640 行，每个候选恰有 S1–S5 五行。物理成功 CI 为按物体重采样后的成功数/实际尝试数之比，正确处理 mouse 只有8个候选和 scissors 无候选的情况；不把缺候选物体伪造为执行过的失败。

| 物体 | 成功 / 执行 | 进入抬升 | 抬升后掉落/丢接触 | 碰撞失败 | 其中涉及桌面 |
|---|---:|---:|---:|---:|---:|
| airplane | 0/40 | 0 | 0 | 31 | 31 |
| bottle | 36/40 | 36 | 0 | 4 | 3 |
| bowl | 16/40 | 22 | 6 | 8 | 8 |
| box | 37/40 | 39 | 2 | 0 | 0 |
| frypan | 1/40 | 15 | 14 | 22 | 22 |
| hammer | 0/40 | 1 | 1 | 39 | 39 |
| mouse | 0/8 | 0 | 0 | 8 | 8 |
| mug | 27/40 | 30 | 3 | 0 | 0 |
| rhino | 15/40 | 20 | 3 | 21 | 15 |
| scissors | 无候选 | 0 | 0 | 0 | 0 |
| 合计 | **132/328** | **163** | **29** | **133** | **126** |

进入抬升后还有2次竞争碰撞失败；因此不能把所有未成功的 lift entrants 都称为掉落。共196次失败，阶段分布为 S1=12、S2=103、S3=50、S4=25、S5=6。碰撞主要集中在接近/闭合过程，且大多数实际碰撞涉及桌面；仅初始几何无碰撞不足以保证整段接近和闭合可行。

历史 ground seed1 为 152/328，本轮为132/328；这里保留负结果，不把搬到桌面包装为整体成功率提升。场景、静置姿态和机器人工作构型改变，ground 不并入本轮统计。平底锅本轮1/40成功带来6/10覆盖，也不足以掩盖其他物体的退步或声称广泛解决薄物体抓取。

## 冻结 V2 门控的桌面消融

| 排序 | Top-5 成功 / 固定预算 | Top-10 成功 / 固定预算 | P@5 差 95% CI | P@10 差 95% CI |
|---|---:|---:|---:|---:|
| original | 19/50 | 37/100 | 参考 | 参考 |
| pads | 19/50 | 37/100 | [0,0] pp | [0,0] pp |
| reach_gate | 20/50 | 40/100 | [0,+6] pp | [−2,+10] pp |
| combined_gate | 20/50 | 41/100 | [0,+6] pp | [0,+10] pp |

Top-5 实际可用45个槽，Top-10可用88个槽，其余只是固定预算缺失槽。联合门控的 P@5 多选中1个成功、P@10多4个；P@5 差的区间下界仍为0，**未通过预注册支持条件**，`gate_conclusion=support_threshold_not_met`。

若当作硬筛选，联合门控接受178/328，保留122/132个真实成功、误拒10个，拒绝103/133个观察碰撞失败。它没有改变全部候选的物理成功总数。reach_gate 也误拒了4个真实成功，说明模拟器中的局部运动学预测不能当作严格的全局可达性证明。

相同候选的原始成功保留与 combined 硬筛选成功保留存在10个单向不一致对，描述性精确 McNemar p=0.001953125；共享物体和初始化的依赖仍存在，不把此值当作排序改善的显著性依据。主推断继续采用物体聚类 CI。

## 图表、验证与限制

下图为真实 MuJoCo 渲染的初始桌面场景，并非成功抓取示例：

![20cm低台面与原机械臂初始姿态](../dual_arm_example/results/tabletop_scene_preview_v1/tabletop_initial.png)

![桌面候选迁移基线的Top-k结果](../dual_arm_example/results/tabletop_baseline_v1_analysis/precision_at_k.png)

```powershell
python tools/analyze_tabletop_baseline.py --run results/tabletop_baseline_v1_seed1 --out results/tabletop_baseline_v1_analysis
python tools/render_tabletop_scene.py --geometry results/tabletop_geometry_v2/manifest.json --out results/tabletop_scene_preview_v1
```

输出目录已经存在，复现时要改新名字。渲染目录也有 run_config、输入几何和候选哈希。图片只展示几何，未挑成功个案作替代统计。

本轮 **46/46 项测试通过**：tabletop7、pair feasibility11、pad collision5、hybrid3、状态恢复1、offline guard3、recovery3、core13。新增验证涵盖真实静置支撑、对象质量/惯量/局部碰撞参数保持不变、实际机器人—桌面相交可被检测、旧输出防覆盖、禁测种子拒绝、候选池大小不等及空池的统计。还完成了9次 smoke 的端到端分析检查。

全池预演额外约149秒；没有声称在线速度提升。该基线只覆盖已见10物体和共享的开发 seed1，没有测试集结果，没有桌面重采点云/候选，没有训练新的几何编码器。M2全80物体协议仍为草案。原资产和结果未改，默认评估行为未改，无依赖安装或 Git 提交。

## 下一步建议

优先在桌面重新采集几何并生成候选，将夹爪—桌面的接近/闭合空间约束纳入候选阶段；目前126次碰撞涉及桌面，冻结门控又有10次误拒，不能靠继续按 IK 残差重排解决。改动需作为新的开发实验预登记、保留原基线，不根据这轮结果放宽执行碰撞阈值。

随后再扩充开发物体与冻结分层划分。对平底锅等已有14/15抬升后失败的情况，还需单独诊断接触稳定性，不能将桌面碰撞过滤当成对抬升稳定性的完整解决方案。
