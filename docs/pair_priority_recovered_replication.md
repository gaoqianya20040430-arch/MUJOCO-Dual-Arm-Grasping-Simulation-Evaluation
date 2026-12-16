# V2 双种子开发复验：禁遥测后恢复 seed2

## 恢复条件与不变项

用户在本机设置 `POWERSHELL_TELEMETRY_OPTOUT=1` 并重新启动工作环境后，本轮核验用户级变量与当前进程变量均为 `1`，`offline_guard.py --diagnose` 通过。PowerShell 启动前退出遥测已经生效。Python 层 socket/DNS/子进程保护也启用；这不是操作系统级的 native DLL 网络隔离，不声称可证明所有可能外连绝对不存在。

在完成上述核验之前没有重试 seed2。之后使用原科学协议与全新恢复目录重新准备，而不是覆盖旧中断目录或绕过其拒绝。之前实际连接的进程和载荷仍没有被直接捕获，因此不把 PowerShell 推测写成已证实的历史归因。

本轮 **只新增 seed2 的 328 次正式执行**，复用已完成 seed1 的 328 次，合计分析 656 次。复用不是新增独立试验。seed3 及所有冒烟重复均不加入主估计。

原候选池、候选顺序/预算、地面场景、门控阈值、IK 与控制器、严格 reach preset、初始噪声方案、主方法、支持条件均保持 `pair_priority_replication.md` 的冻结版本。主比较仍是 combined_gate vs original；reach_gate 只是消融，不能在看到结果后更换主方法。

## 启动兼容问题与新目录

初次禁网络保护下导入 MuJoCo 时，Python 3.14 的 Windows 版本查询尝试本地子进程，被 guard 拒绝，尚未开始仿真。原 `OfflineViolation(RuntimeError)` 没有被标准库的 OSError 回退分支处理。现改为 `PermissionError` 的子类；所有网络、DNS 和子进程仍拒绝，但标准库能够回退到本地 Windows API。没有放行任何子进程，也没有更改仿真规则。

首次恢复目录 `results/paper_pair_priority_v2_recovered/` 保留只读；正式使用全新的 `results/paper_pair_priority_v2_recovered02/`。其中父 `run_config.json` 在新结果产生前保存科学协议、所有原输入/代码哈希、恢复原因和原 seed1 的逐文件哈希。seed1 的 25 个文件复制后逐字节哈希复核一致，原文件不修改。

新 guarded seed2 冒烟为 mug/bowl/hammer 各原前三候选，共 9 次，完整预演和执行约 14 秒，未再出现保护异常或审批拦截；冒烟不进入正式统计。

## 新增工具和验证

- `tools/recover_priority_replication.py`：新目录准备、验证原冻结输入/代码、保留科学条件、只读复制 seed1 并逐文件核验。
- `tests/test_priority_recovery.py`：3 项验证原结果与协议保持不变、旧目录不能复用、缺少 opt-out/预测被篡改时拒绝写入。
- `tools/offline_guard.py` / `tests/test_offline_guard.py`：3 项验证网络/DNS/子进程被实际 audit hook 拒绝、缺少宿主 opt-out 时失败关闭，以及系统版本查询可回退而不放行子进程。

所有命令在 `dual_arm_example/` 中运行，本机 Python 是 `C:\Users\gaoqi\AppData\Local\Python\bin\python.exe`：

```powershell
python tools/offline_guard.py --diagnose
python tools/recover_priority_replication.py --source results/paper_pair_priority_v2_replication --out results/paper_pair_priority_v2_recovered02
python tools/offline_guard.py tools/run_pair_feasibility.py --seed 2 --priority-gates --smoke --out results/paper_pair_priority_v2_recovered02/smoke_seed2_guarded
python tools/offline_guard.py tools/run_pair_feasibility.py --seed 2 --priority-gates --out results/paper_pair_priority_v2_recovered02/seed2
python tools/validate_pair_priority.py --summarize results/paper_pair_priority_v2_recovered02 --out results/paper_pair_priority_v2_recovered02_analysis
```

已存在的输出目录不能用于重跑。无新依赖、无旧资产/结果修改、无 Git 提交、无测试种子或测试物体运行。预算仍低于两小时。

## 用户决定的下一阶段：桌面并重建基线

用户已明确选择“改为桌面，重新建立基线”。选择已保存为 `config/paper_protocol.yaml` 和 `config/object_split.json` 的 **M2 草案**，不是已冻结协议。目标暂定 80 个物体，开发/测试各 40；现有 10 个被查看过的物体全部留在开发侧，还有 70 个资产 ID 未选择，测试列表仍为空、测试执行被禁用。

草案不猜定桌面高度：原机器人初始 TCP 约 z=0.272 m，直接加入更高桌面可能产生初始穿透，需要先联合验证桌面几何和机械臂初始姿态。正式物体选择、分层、资产哈希和随机化范围完成后才能冻结；不能把本轮地面结果并入未来桌面基线。

## 完成结果：656 次开发复验

seed2 已在保护条件下完成，预演和执行约 481 秒，未再出现遥测审批拦截。完整统计写入 `results/paper_pair_priority_v2_recovered02_analysis/`。总计 **656 条正式试验、3280 条阶段记录**，其中 seed1/seed2 各 328 次，各成功 152 次，合计 **304/656**。9 次 guarded smoke 不计入这些数字；此前中断的 seed2 也不计入。

所有冻结输入和代码哈希、每种子的预测 checkpoint、seed1 复制前后文件均核验通过。两个种子的预测表哈希不同，预演错误为 0。统计时先在每个物体内平均两个种子，实际 bootstrap 仍为 **10 个物体簇**，不是 20 个物体或 656 个独立环境。

### 主指标与消融

| 排序 | Top-5 成功 / 固定预算 | Top-10 成功 / 固定预算 | P@5 差的物体配对 95% CI | P@10 差的物体配对 95% CI |
|---|---:|---:|---:|---:|
| original | 44/100 | 80/200 | 参考 | 参考 |
| pads | 44/100 | 80/200 | [0,0] pp | [0,0] pp |
| reach_gate（消融） | 48/100 | 92/200 | [0,+12] pp | [0,+16] pp |
| combined_gate（冻结的主方法） | 50/100 | 90/200 | [0,+14] pp | [0,+15] pp |

Top-5 实际可用 90 个候选槽，固定预算 100；Top-10 实际可用 176，固定预算 200。缺候选预算槽没有被冒充为实际失败试验。

combined_gate 的 P@5 为 50%，相对原排序 44% 增加 6 pp；P@10 为 45%，相对原排序 40% 增加 5 pp。每个种子分别都是 original 22/50、40/100，combined_gate 25/50、45/100；两个种子的数值改善均复现。

但是，预登记支持条件要求 P@5 差的物体 bootstrap CI **下界大于 0**，当前下界仍为 0，因此 `primary_supported=false`，结论为 `support_threshold_not_met`。应写为：**尚未成立；在已见开发物体上出现可重复的数值改善，但没有通过预登记统计门槛，更无未见物体泛化证据。**

reach_gate 在 P@10 上高于 combined_gate，但它是预先声明的消融，不据此事后替换主方法。只检查到 10 个开发物体，增加相似初始化并未增加物体多样性；绝不能通过把重复种子当成独立物体来收窄区间。

### 硬筛选的收益与损失

| 硬筛选 | 接受 / 全部 | 保留成功 / 全部真实成功 | 误拒成功 | 拒绝碰撞失败 / 全部观察碰撞失败 | 拒绝已观察 reach failure |
|---|---:|---:|---:|---:|---:|
| pads | 640/656 | 302/304 | 2 | 14/260 | 0/20 |
| reach_gate | 634/656 | 304/304 | 0 | 2/260 | 20/20 |
| combined_gate | 374/656 | 290/304 | 14 | 208/260 | 20/20 |

联合门控提前排除 80% 的观察碰撞失败，但仍漏过 52 次，并误拒 14 个真实成功。它没有将原物理成功总数 304 增加，也没有扩大成功物体覆盖：仍为 5/10。用于排序时优先级改变与用于硬拒绝时丢弃成功应分开说明。

同候选成功保留的原始 McNemar 为 14 对由成功变为拒绝、0 对反向，描述性 p=0.0001220703125。候选与种子共享物体/初始化结构，该 p 不替代聚类推断，也不是排序改进的显著性证据。

![V2 双种子冻结复验结果](../dual_arm_example/results/paper_pair_priority_v2_recovered02_analysis/precision_at_k.png)

### 验证与范围

本轮 **39/39 项单元和回归测试通过**：pair feasibility 11、pair collision 5、hybrid 3、完整状态恢复 1、core 13、offline guard 3、recovery 3。另对 M2 YAML/JSON 草案做了解析、集合分离、物体计数和禁用测试执行检查。

双种子全池预演本身累计约 304 秒，不能声称在线总耗时优于原排序。已知仿真几何、单次共享初始扰动、离散局部 IK 和未知物体泛化等限制仍然保留。没有训练 sensing 几何学习模型，没有扩大资产清单，没有运行 M6 测试数据，没有修改默认评估入口或提交 Git。

### 下一步

按用户已确认的选择推进桌面：先生成独立场景并检查桌面/初始机器人几何，再为桌面重新建立基线。原地面结果仅作为历史开发证据。M2 草案中的桌面高度、完整 80 个物体 ID、分层划分与随机化细节仍需完成，草案目前不能冻结为正式测试协议。
