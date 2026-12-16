# 持续 workflow：桌面重新感知、支撑约束与几何小模型

## 本轮完成状态（2026-12-14）

已结束所有启动的任务，未保留后台长任务。正式执行646对候选×开发种子1/2/3=1938次，767/1938成功，9690行阶段记录，6/10物体出现成功；另有11次脚本冒烟及4次选定诊断回放，均不混入正式统计。已接入真实本地PTv3预训练判别器并导出512维几何特征，也完成冻结编码器＋小MLP头的探索性LOPO。61项相关检查通过。所有正式候选、阶段完整性、模型划分、预测与原始文件哈希核验通过；失败/旧数值版本保留，源码快照哈希核验通过。

统一比较在**开发种子2与3**，以同一池、同一固定预算统计。seed1仅训练留一小头或作开发分析；不存在M6未见基准验证。

| 方法 | P@5 | P@10 | P@40 |
|---|---:|---:|---:|
| 原始排序 raw | 39/100 | 75/200 | 274/800 |
| 支撑硬筛选 support | 38/100 | 68/200 | 253/800 |
| 解析/PCA特征＋逻辑回归 | 38/100 | 72/200 | 273/800 |
| 冻结预训练单抓取min分数 | 30/100 | 72/200 | 271/800 |
| 冻结预训练编码器＋小MLP（v2） | 30/100 | 64/200 | 277/800 |

MLP v2的P@5差值−9个百分点（对象bootstrap95%CI −21至0），P@10差值−5.5个百分点（CI −13至+0.5）；P@40微增不能替代预定P@5/P@10指标。9/10折训练无收敛警告，箱子折仍达到3000次上限，因此这不是充分收敛后的架构定论。当前方法均未展示前排成功率改进，不作为默认策略。

结论：新感知/预训练几何接口已跑通，但“几何理解让双臂排序更好”尚未得到支持。反例揭示名义指节/姿态与实际控制的差异；单抓取预训练分数也不能直接保证双臂协调。下一步先补齐70个候选资产的实际几何、桌面资格与家族分组，形成可供审核的M2完整协议，再用更多开发物体验证轨迹/执行感知特征。现有10个物体永远保持开发身份，最终测试未动用。额度查询接口不可用，不能声称已耗尽账户额度。

最终核验与比较：`dual_arm_example/results/tabletop_workflow_checkpoint_v1/verification.json`、`comparison.csv`。复验原始结果为 `dual_arm_example/results/tabletop_seed3_v1/formal/analysis.json`；预训练探索为 `tabletop_pretrained_v2_analysis/analysis.json`；小MLP为 `tabletop_pretrained_mlp_v2/analysis.json`。

![同一开发种子与固定预算的比较](../dual_arm_example/results/tabletop_workflow_checkpoint_v1/method_comparison.png)

用户要求持续按 workflow 推进。本轮使用有明确截止条件的自动程序，不通过无意义循环耗额度；额度查询接口不可用，因此无法声称精确运行到账号额度耗尽。单个物理 campaign 预算上限 6600 秒，不运行测试集、不安装依赖、不改旧资产/结果、不提交 Git。

## 预登记物理实验

`tools/run_tabletop_sensing_campaign.py` 在全新目录先冻结配置、代码/输入哈希、种子、固定池/选择预算和统计标准。使用已通过资格检查的 `tabletop_geometry_v2/manifest.json`，现有10个已见开发物体，原严格 reach/collision 执行器和0.005rad共享初始关节噪声不变。

1. 从桌面重新渲染五视角640×480 RGB-D，工作区 lookat=(0,.6,.24)m、distance=.6m；保存 RGB、深度、内外参和掩码。物体掩码仍使用模拟器 segmentation，属于有特权的 best-case 输入，不能说已实现真实视觉分割。
2. 用**未分割的**深度融合云，在工作台校准 ROI 中 RANSAC 拟合支撑平面（4mm、200次、seed123）。需 normal_z≥.95、至少100内点、内点比例≥.3、拟合高度距.20m校准值≤30mm，无失败回退或阈值放宽。
3. 物体点云用既有 PCA 法向/patch 和多尺度描述子；seed0、800个单抓取采样种子、40 patches。单抓取和预抓取支撑高度用拟合高度。每物体原上游质量顺序固定最多80对。
4. 新 `perception/support_surface.py` 用真实启用的指垫 box FK 模板，检查与深度拟合支撑板的平移接近 sweep，以及按感知宽度截断的9点闭合网格；SAT margin固定1mm。板的尺寸.8×.7×.04m来自校准，姿态来自深度拟合。它不覆盖机械臂、视觉-only手掌、桌腿、动态闭合，也不是连续转动扫掠证明。
5. 三个固定对照：raw=原序前预算个；support=支撑检查通过的原序前预算个；pair_support=支撑与既有双夹爪检查都通过的原序前预算个。**拒绝后不拿失败候选补位**，缺少可选候选保留为预算空槽。
6. 所有固定池候选都执行，包括筛选拒绝者，开发seeds1、2各一次。每次恢复完整状态，噪声按scene/seed固定。生成与特征文件在任何执行前写完并哈希锁定，运行结束再核验。

主比较预先固定为 support vs raw，P@5物体配对CI下界>0、P@10不下降，而且每个种子P@5/P@10不下降才算通过。pair_support为消融，不事后换主方法。预算指标取5、10、40；先在物体内平均种子，再5000次物体bootstrap（seed0）。同候选筛选成功保留作描述性精确McNemar，不把依赖样本当独立环境。

已完成3物体×前3候选的端到端冒烟（约47秒），包含一个实际成功被支撑门控误拒的案例；未据此调参。正式目录为 `results/tabletop_sensing_v1_campaign/`，自动完成生成、两个种子执行和统计后写 `progress.json: COMPLETE`；异常或预算截止会写 STOP.json 并保留部分数据，不输出伪完整结论。

## 几何小模型的独立预登记

`tools/learn_tabletop_geometry.py` 的新实验在源 campaign 尚未完成时保存方案，然后等待完整标签；源程序中止时不训练。

- 特征仅来自候选、点云、深度拟合支撑与几何检查：22个配对/上游质量/支撑特征，加左右TCP近邻的2×18个冻结多尺度PCA描述子，共58维。没有力反馈、成功标签、失败阶段或场景身份作为数值特征。
- 一个固定配置：训练折内 StandardScaler + LogisticRegression(C=1,balanced,max_iter1000,random_state0)，不搜索超参数。不是预训练神经几何编码器。
- 按开发物体留一：每折只用**其他物体的seed1标签**训练。被留出物体的全部预测先保存并checkpoint，再读取seed2评估标签。模型权重、标准化参数和每折训练物体清单保存为JSON。
- 主评估为开发seed2的macro固定预算P@5/P@10，按物体bootstrap；与同池raw及support对照。当前物体所有候选与所有初始化都被排除在训练折外。
- 这是受早期开发失败启发的探索性LOPO，不是M6未见测试；即使数值改善也不能声称最终泛化成立。

模型程序输出到 `results/tabletop_geometry_head_v1/`，自主等待源数据完成后运行；不需要人为为每个阶段再次输入“继续”。输入/模型代码变化、缺少完整种子或任何泄漏检查失败都会停止。

## M2目录与候选清单准备（无新物体仿真）

已通过GitHub只读连接获取上游1030个模型的完整目录，固定源码commit `6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c`。来源：<https://github.com/kevinzakka/mujoco_scanned_objects>。目录记录在 `results/gso_catalog_v1/`，XML为MIT、3D资产为CC-BY-4.0。

`tools/plan_gso_shortlist.py` 仅按名称类别、固定SHA排序和去除颜色/数字变体的家族规则，形成70个新增模型的**暂定清单**，加现有10个开发物体目标80。类别分布：电子10、工具15、容器15、家居15、玩具15。结果在 `results/gso_shortlist_v1/`。

这些70个模型**没有下载、没有运行、没有分配开发/测试集，也没有冻结为最终清单**。几何尺寸、台面适配、近重复家族、每个文件哈希仍要核验；名称规则不等于可靠语义标注。现有10个已看过的物体永远不能改称未见测试物体。

## 正式结果：双种子重新感知与几何小模型

`tabletop_sensing_v1_campaign` 已完整结束：646对候选×2个开发种子=1292次物理执行，6460行阶段记录；512/1292成功（39.63%，对象bootstrap95%CI 13.49%–65.39%），5/10个物体出现成功。10/10物体有候选，鼠标22对、犀牛62对、剪刀2对，其余各80对。不存在被删除的零成功物体，也未与旧候选迁移基线合并。

| 排序/筛选（种子1+2） | P@5 | P@10 | P@40 | 相对raw的P@5差值95%CI |
|---|---:|---:|---:|---:|
| raw | 38/100 | 74/200 | 274/800 | 0 |
| support | 38/100 | 68/200 | 252/800 | −6至+6个百分点 |
| pair_support | 36/100 | 66/200 | 250/800 | −6至0个百分点 |

固定预算包含无法补满的空槽，不能改用筛选后的可用数量充当分母。主假设未获支持：support的P@5没有改善，P@10下降3个百分点。

支撑筛选排除了528/588次执行碰撞，其中510/522次为桌面碰撞；但误删79/512次成功（碗52、杯子11、犀牛16）。联合双夹爪筛选误删98/512次成功。相同候选成功保留的McNemar数值仅作描述，候选共享初始化、对象及筛选的单向丢弃结构，不应用其很小的p值替代P@k改进证据。

`tabletop_geometry_head_v1` 也已完成：58维特征、10折开发物体留一，646行训练样本；每折均排除当前对象，全部预测在读取种子2标签前保存并checkpoint。

| 种子2比较 | P@5 | P@10 | P@40 |
|---|---:|---:|---:|
| raw | 19/50 | 37/100 | 137/400 |
| support | 19/50 | 34/100 | 126/400 |
| geometry_lr | 19/50 | 36/100 | 137/400 |

geometry_lr的P@5差值为0，95%对象bootstrapCI为−12至+12个百分点；P@10差值−1个百分点，CI为−3至0个百分点。小模型未达到预先声明的支持标准，不提升为默认排序器，也不声称几何学习已经提高成功率。它是PCA描述子+逻辑回归，并非接入了预训练神经几何编码器。

原始结果：`dual_arm_example/results/tabletop_sensing_v1_campaign/analysis/analysis.json`、`dual_arm_example/results/tabletop_geometry_head_v1/analysis.json`。

![按物体统计执行结果](../dual_arm_example/results/tabletop_failure_audit_v1/failure_counts.png)

## 反例回放：名义几何与执行轨迹的差别

`tools/audit_tabletop_failures.py` 保存完整失败分类及反例表；522/1292次为桌面碰撞，588/1292次为任意被执行守卫拒绝的碰撞。全部失败中，458次在S2、178次在S3结束；只是改善候选排序无法为本来没有成功候选的5个物体创造可行抓取。

`tools/replay_support_counterexamples.py` 按固定后验规则选取每个误拒物体的最小候选ID，并加入一个漏检桌面碰撞：bowl#1、mug#4、rhino#1、airplane#46。4/4重现源结果，控制tick记录不改变原执行器/守卫；它们不加入独立性能样本。

| 反例 | 名义模型最小平面间隙 | 实际S2最小桌面间隙 | S2结束目标姿态误差 | 原结果 |
|---|---:|---:|---:|---|
| bowl#1 | 张开接近−10.26 mm | +6.27 mm | 15.66 mm / 13.10° | 成功，误拒 |
| mug#4 | 张开接近+0.30 mm | +19.17 mm | 13.28 mm / 8.15° | 成功，1 mm margin触发误拒 |
| rhino#1 | 闭合−1.13 mm | +4.85 mm | 14.35 mm / 12.28° | 成功，误拒 |
| airplane#46 | 闭合+4.42 mm | +7.83 mm | 6.79 mm / 0.63° | S3指令碰撞，漏检 |

rhino的实际S3最小间隙为−0.173 mm，仍在当前1 mm碰撞穿透容差内；不能把其成功描述为完全无几何接触。airplane的实际S3控制tick间隙最低+0.518 mm，但下一指令预测被守卫拒绝，不能把未执行的指令当成已发生的物理穿透。名义间隙是相对拟合无限平面，实际间隙是相对有限真实桌面；这些选定反例只能提示模型失配，不能证明单一因果机制。

观测到张开时左右外指节并非统一0 rad，闭合时也并非相同角度：例如airplane右夹爪名义截断0.3 rad，实际两外指节分别到约0.441/0.599 rad。固定TCP姿态+对称闭合的静态筛选与真实柔性约束、接触和跟踪有偏差。后续应在新实验中验证状态感知的夹爪运动模型及轨迹特征；本轮没有根据反例改阈值或重训。

![原执行器反例回放](../dual_arm_example/results/tabletop_counterexample_replay_v1/counterexample_replays.png)

## 追加开发种子3复验（运行前固定）

`tools/replicate_tabletop_geometry.py` 只允许上述10个已见开发物体、固定种子3、已有646对候选以及已完成LOPO模型的预测。先检查源配置/几何/代码/模型哈希，再把预测复制并checkpoint，才执行新种子的物理试验；不重训、不改阈值。比较raw、support、pair_support、geometry_lr，主指标为geometry_lr相对raw的P@5差值对象bootstrap下界>0且P@10不下降。独立预算1800秒、最多800次；仍在本轮总预算2小时以内。

先在箱子的两个候选上做脚本冒烟，再新目录执行全池。冒烟不计入正式复验；源实验和模型目录只读。该复验只检验新初始化，不能证明新物体泛化，也不能替代M6。

此前54项回归检查全部通过，复验新增3项通过，共57项。新增测试覆盖旧输出拒绝、测试种子协议拒绝、固定预算分母及软排序保留被硬筛选拒绝的成功方案。

## 命令

## 真实冻结预训练模型：独立探索实验

本地已有GraspGen-X权重与CUDA环境，未下载、安装或更新依赖。新增 `tools/score_tabletop_pretrained.py`，直接加载现有 `release/dis/epoch_1056.pth` 的PTv3vanilla判别器（512维物体编码），模型参数全部冻结；不调用生成器、不训练、不读取执行标签。每个物体使用原新感知点云，按上游固定3500行采样并减采样后质心；候选TCP经已有校准的逆变换回网络坐标，同样减去质心，往返断言通过。左右单抓取分别评分，固定双臂分数=min(left,right)，无阈值、无拒绝，平分按原ID。

第一次冒烟 `tabletop_pretrained_v1_smoke` 保留STOP记录：现有神经环境MuJoCo旧版不能加载4.0 XML的geom solmix属性；上游导入的自动下载尝试被离线保护阻止，没有执行下载。失败版本源码另存 `score_tabletop_pretrained_v1_failed.py`。修复理由是运行时兼容性，不是根据标签调整方法：`export_tabletop_calibration.py` 使用MuJoCo4.0读取10个场景并生成哈希绑定的校准JSON，神经环境仅读这些JSON；显式设置现有本地权重/资产路径防止导入下载。XML与物理设置未改动。

第二次冒烟 `tabletop_pretrained_v2_smoke` 成功完成箱子80对/160个单抓取评分、输出(1,512)特征。正式推理 `tabletop_pretrained_v2` 固定覆盖646对候选；每个输出保存候选ID、左右置信度、左右logit、min分数及物体编码，记录权重/代码/点云/候选哈希。

新增 `tests/test_pretrained_scoring.py` 的旋转、TCP偏移、场景质心联合往返和非法旋转拒绝2项通过，总相关验证59项。`analyze_pretrained_tabletop.py` 将预训练排序独立评估在开发种子1/2/3，先保存预测checkpoint，再读标签，并对物体聚类统计。该设计发生在PCA小模型负结果之后，只能算复用开发集的探索分析；预训练物体重叠也未知，不能声称独立或未见物体泛化。

## 冻结预训练编码器＋小MLP头

`tools/learn_pretrained_tabletop_head.py` 用上述冻结输出，联合58个解析特征、左右两个判别logit，以及512维物体编码在训练折内降成8维，共68维输入。每折PCA只拟合另外9个**唯一物体**，StandardScaler与小MLP只使用另外物体的seed1候选标签；留出对象不参与任何拟合。MLP为单隐藏层16节点ReLU、LBFGS、L2 alpha=1、random_state=0、自然类别频率；没有架构/超参数搜索。所有10折预测保存checkpoint后，此工具才读取seed2/3评估标签。

`tabletop_pretrained_mlp_v1` 固定300次迭代，10/10折均报告迭代上限未收敛。保留原结果与 `learn_pretrained_tabletop_head_v1_snapshot.py` 源码快照。`tabletop_pretrained_mlp_v2` 只把数值迭代预算提高到3000，改变理由是训练未收敛，不是性能选择；特征/网络/正则化/种子/划分不变，也不重新运行物理标签。v1在seed2的P@5=16/50、P@10=33/100，seed3为15/50、32/100；因为未收敛，不应把这些数值当成该方法充分优化后的性能。

`tests/test_pretrained_head.py` 的2个独立检查通过：改变留出对象的点云编码、候选特征和标签不能改变PCA、scaler或MLP拟合状态；训练对象单类别时只使用训练先验。相关验证总计61项通过。本小头的设计发生在已知开发负结果之后，依然只是探索性LOPO，不能替代M6。

## M2接触参数审计

新增 `tools/audit_tabletop_contacts.py`，只读取已合格的10个桌面场景；每个场景在相同名义沉降位姿上，以内存副本逐一改变物体滑动摩擦（0.4/0.8/1.2）或solref时间常数（0.01/0.02/0.03），直接读取MuJoCo生成的接触参数，不执行抓取、不修改XML。70个参数状态全部完成，所有源文件哈希保持一致，结果为 `results/tabletop_contact_audit_v1/audit.json`。

10/10物体的桌面接触都显示：物体摩擦0.4与0.8时，实际接触滑动摩擦均为1.0；物体摩擦1.2时才是1.2。因此仅随机化物体摩擦不能声称实现了桌面接触0.4–1.2的扫描。正式M2随机化协议必须分别定义桌面、物体及指垫的参数和实际接触范围，再冻结；当前实验保持原物理参数。

## 运行命令

在 `dual_arm_example/` 下运行，已有目录不可复用：

```powershell
python tests/test_support_surface.py -v
python tools/run_tabletop_sensing_campaign.py --geometry results/tabletop_geometry_v2/manifest.json --smoke --out results/tabletop_sensing_v1_smoke
python tools/run_tabletop_sensing_campaign.py --geometry results/tabletop_geometry_v2/manifest.json --out results/tabletop_sensing_v1_campaign
python tests/test_geometry_head.py -v
python tools/learn_tabletop_geometry.py --campaign results/tabletop_sensing_v1_campaign --out results/tabletop_geometry_head_v1 --wait
```

以上任务均已实际完成；不可直接复制命令覆盖它们的输出。额度不可读、预算到期、上游失败或需人工决定的协议冻结点均是明确边界，不伪称后台无限运行。其他本轮命令如下，复现时必须换全新输出目录：

```powershell
python tools/continue_tabletop_replication.py --campaign results/tabletop_sensing_v1_campaign --head results/tabletop_geometry_head_v1 --out results/tabletop_seed3_v1
python tools/audit_tabletop_contacts.py --geometry results/tabletop_geometry_v2/manifest.json --out results/tabletop_contact_audit_v1
python tools/export_tabletop_calibration.py --campaign results/tabletop_sensing_v1_campaign --out results/tabletop_gripper_calibration_v1
..\.graspgenx-venv\Scripts\python.exe tools/score_tabletop_pretrained.py --campaign results/tabletop_sensing_v1_campaign --checkpoint ../.graspgenx-runtime/checkpoints/release/dis --calibrations results/tabletop_gripper_calibration_v1 --out results/tabletop_pretrained_v2
python tools/analyze_pretrained_tabletop.py --campaign results/tabletop_sensing_v1_campaign --scores results/tabletop_pretrained_v2 --replication results/tabletop_seed3_v1/formal --out results/tabletop_pretrained_v2_analysis
python tools/learn_pretrained_tabletop_head.py --campaign results/tabletop_sensing_v1_campaign --neural results/tabletop_pretrained_v2 --replication results/tabletop_seed3_v1/formal --max-iter 3000 --out results/tabletop_pretrained_mlp_v2
python tools/finalize_tabletop_campaign.py --out results/tabletop_workflow_checkpoint_v1
```

## M2 全量资产检查更新（2026-12-14）

后续已补齐 `gso_assets_v2` 的 70 个新模型、2,450 个原始文件，并全部通过固定哈希与静态桌面检查。`gso_geometry_v2` 报告 70/70 静态通过；结合原有 10 个物体共有 80 个静态代理。`gso_asset_review_v2` 的六页预览全部已查看，`gso_family_review_v2` 记录 80 个物体的 286 对几何邻近提示。

视觉复核另标记了 6 个多部件扫描和 3 个软质午餐包，因此主实验范围暂有 61 个未标记新扫描加原有 10 个开发物体，共 71 个暂定物体。静态合格不能代替单刚体语义资格；新物体仍未产生抓取标签或分配开发/测试身份。完整结果、疑点与后续工作见 [新增 GSO 资产与桌面资格检查](gso_catalog_qualification.md)。M2 继续保持未冻结，测试执行禁用。
