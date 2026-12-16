# 扫描物体扩展与 sensing 几何学习调研

日期：2026-12-11。扫描物体由 3 个扩展为 10 个，完成 328 次候选评估与 1640 条阶段记录。
本轮完成多尺度几何特征、原始感知数据保存、预训练模型输入导出及轻量学习排序实验。
大型预训练点云/抓取网络的权重尚未下载或运行，不能把本轮结果归因于这些网络。

## 1. 十个真实扫描物体

新增平底锅、锤子、剪刀、飞机玩具、犀牛玩具、护发产品容器和礼盒。
每物体保留原始扫描 mesh、纹理、32 个凸分解碰撞网格和原始 MJCF。
新增 245 个上游文件全部通过大小及 Git blob SHA-1 校验；模型均通过 1000 步落地稳定检查。
来源、授权及文件身份保存在 `config/scanned_objects.json` 和各目录的 `provenance.json` 中。

![扫描物体](../dual_arm_example/results/scanned_objects/expanded/scanned_objects_overview.png)

| 扫描物体 | 生成双手候选 | 实际仿真 | 成功 | 成功率 |
|---|---:|---:|---:|---:|
| 礼盒 gso_box | 40 | 40 | 40 | 100% |
| 护发产品容器 gso_bottle | 40 | 40 | 35 | 87.5% |
| 杯子 gso_mug | 40 | 40 | 32 | 80.0% |
| 碗 gso_bowl | 40 | 40 | 32 | 80.0% |
| 犀牛玩具 gso_rhino | 40 | 40 | 10 | 25.0% |
| 飞机玩具 gso_airplane | 40 | 40 | 0 | 0% |
| 平底锅 gso_frypan | 40 | 40 | 0 | 0% |
| 锤子 gso_hammer | 40 | 40 | 0 | 0% |
| 鼠标 gso_mouse | 8 | 8 | 0 | 0% |
| 剪刀 gso_scissors | 0 | 0 | 0 | 无双手候选，不计算成功率 |

配置固定为 `config/collision_aware.yaml`：视觉候选、原 min-jerk、IK 避碰和命令碰撞拦截。
目标抬升 0.30 m、保持 2 s；成功阈值为抬升至少 0.24 m、保持至少 1.9 s，且未触发接触丢失、
掉落或碰撞拦截。各模型保持扫描原尺寸，质量均假设为 0.20 kg，摩擦参数沿用现有配置。
单随机种子、无关节噪声，物体 mask 来自仿真 segmentation。成功率仅适用于这一受控测试。

每物体最多测试 40 个候选。此处杯子/碗的 40 次结果与前文 60 次实验分母不同，不应混合。
149/328 为本轮已生成候选的汇总成功数；剪刀没有候选这一失败阶段另列，未隐去。

飞机的失败包括接近/闭合碰撞与闭合单侧无接触；锤子的 40 次均被命令或实际碰撞检查终止。
平底锅既有碰撞，也有抬升掉落与失去接触。鼠标 8 次均在接近阶段触发指尖-地面命令碰撞。
剪刀有 9 个单手候选，但配对过滤后没有双手候选。

## 2. 当前 sensing 能做什么

现有流程为五视角 RGB-D → 世界坐标点云 → 目标提取、过滤与法向估计 → 局部 patch/方向族
→ 单手抓取采样 → 双手配对。法向、曲率、聚类和评分规则主要是几何启发式。
此前没有预训练的三维编码器，也没有学习“把手”“薄边缘”等语义部件的模型。

本次增加 `perception/surface_geometry.py`：对每个点的 16、32、64 邻域提取 18 维几何特征，
包括线性度、平面度、散射度、表面变化率、法向一致性和邻域半径。这些是可解释几何描述，
不是语义分割结果，也不能直接等同于材质、质量、摩擦或真实接触稳定性。

感知输出现在可保存完整 RGB、depth、相机 K/T_wc 和目标 mask，并导出逐点 XYZ、RGB、normal。
坐标为 MuJoCo world、米制、Z-up；输入和标签均不依赖读取目标物体的原始 mesh 来提取特征。
仿真 mask 仍是已知目标分割条件，未声称完成真实场景的未知物体分割。

## 3. 轻量几何学习实验：没有证明更好的排序

使用观测点云和抓取位姿形成 67 维特征，以仿真成功/失败为监督，训练随机森林评分器。
训练输入不含物体名称、候选编号、接触/失败结果或评估指标；标签仅作为训练目标。
固定候选池来自原规则生成，没有额外挑选有利候选。

验证采用按物体 Leave-One-Group-Out：9 个有候选物体中，每次完整留出一个物体，训练集不含
该物体任何候选。剪刀没有候选，未进入学习评估。超参数固定，未按验证成绩反复调整。

| 指标 | 原规则 | 几何学习评分 |
|---|---:|---:|
| 留出物体的 macro Precision@5 | **53.33%** | 51.11% |

跨折汇总 AUC 为 0.925、AP 为 0.851，但它们不能代替同一物体内部的抓取排序效果。
4 个物体的现有候选全部失败，排序器无法从这个池中选出成功抓取；另一些物体的规则前五项
已经全部成功。因此，本轮没有证明轻量学习优于规则，默认抓取排序保持不变。

保存的 `geometry_ranker.joblib` 是小数据研究基线，不是大型预训练几何模型。完整训练模型
使用了所有 9 个物体，不能再用它在同一批物体上打分并声称是独立测试。
独立于训练物体的预测和划分记录保存在 `geometry_learning/` 中。

## 4. 更值得接入的公开代码

以下结论来自各项目的官方仓库与发布页，尚未在本项目做推理性能验证。

| 方法 | 作用 | 与本项目的衔接 | 建议 |
|---|---|---|---|
| [GraspGen-X](https://github.com/NVlabs/GraspGenX) | 从观测点云生成 6-DoF 抓取，结合夹爪几何表示 | 生成单手候选，再接现有双手配对与 MuJoCo 评估 | 优先作为抓取生成后端 |
| [PTv3 / Sonata](https://github.com/Pointcept/PointTransformerV3) | 预训练逐点三维特征，可研究局部区域相似性与结构表征 | 用特征替换或补充 patch 聚类、候选特征与评分头 | 优先作为通用几何表征研究 |
| [GS-Net / Graspness](https://github.com/graspnet/graspness_unofficial) | 学习局部可抓取性并生成抓取候选 | 替换随机 seed/启发式优先级，再保留双手约束 | 可作为抓取感知基线；该仓库明确为非官方实现 |
| [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet) | 场景点云到接触相关抓取分布 | 单手候选后端 | 可作经典对照，安装栈较旧 |

GraspGen-X 官方提供跨夹爪预训练模型；其发布的
[gripper_descriptions](https://huggingface.co/datasets/adithyamurali/gripper_descriptions)
列有 `robotiq_2f_85`。原 GraspGen 的直接支持列表是 Panda、Robotiq 2F-140 和吸盘，
所以本项目应优先核对 GraspGen-X 的 85 型配置，而不是直接套用 140 型的几何。
GraspGen-X 代码为 Apache 2.0，权重为 NVIDIA Open Model License。

PTv3 当前发布版支持 CPU 与 GPU，并可加载 Sonata 等预训练权重；这些编码特征不是现成的
抓取成功概率，也不自动保证产生把手/边缘语义标签。当前代码与各模型权重的授权不同，
例如 Sonata 权重发布为 CC BY-NC 4.0。

GS-Net 实现依赖 PyTorch、MinkowskiEngine 及编译算子；MinkowskiEngine 不是当前项目的
Mink 逆运动学库。Contact-GraspNet 官方测试环境为 Python 3.7、TensorFlow 2.2、CUDA 11.1。

本机具备 NVIDIA RTX 5060 系列 8 GB 显存，但当前 Python 3.14 环境中的 PyTorch 2.14.1
为 CPU 版，`torch.cuda.is_available()` 为 False。预训练后端应使用独立推理环境；
GraspGen-X 的完整环境文档推荐 Python 3.11/3.12。PTv3 可先尝试 CPU 原型。

接入时需要显式校准外部网络的夹爪基座坐标与本项目 `ur_grip_site` 的 TCP 偏移、轴方向、
夹爪开口和单位。模型输出仍需目标-夹爪/地面碰撞过滤、双手配对、可达性检查与分阶段物理评估。
神经网络不能消除薄物体贴地导致的机械几何限制。

推荐方向：使用预训练模型改善候选生成，同时保留当前可解释特征、规则与仿真作为对照；
后续增加更多未见物体和有噪声/遮挡的输入，再评价是否真正改善了感知泛化与抓取表现。

## 5. 文件与复现

主要代码均在 `dual_arm_example/`：

- `config/scanned_objects.json`：10 个物体来源与文件身份。
- `perception/surface_geometry.py`：位于 `bimanual_grasp/` 下的多尺度特征与候选特征。
- `tools/learn_geometry_ranker.py`：按物体留一验证和研究模型保存。
- `tools/export_geometry_model_inputs.py`：导出逐点 XYZ/RGB/normal，未调用预训练网络。
- `tools/summarize_expanded_objects.py`：汇总并验证零候选场景。
- `tests/test_surface_geometry.py`：刚体变换不变性和线/平面区分检查，已通过。

实验数据在 `results/scanned_objects/expanded/`：`perception/`、`model_inputs/`、
`eval_a/`、`eval_b/`、`eval_c/`、`geometry_learning/`，以及 `object_summary.csv`、
`failures.csv` 和 `all_trials.csv`。每个成功样本均通过既定抬升/保持与离散碰撞检查。

从 `dual_arm_example` 运行；新的实验使用新的输出目录保留既有结果：

```powershell
python run_perception.py --scenes 'gso_*' --num-pairs 40 --figures --save-rgbd --out results/new_geometry/perception
python run_eval.py --config config/collision_aware.yaml --method visual --scenes 'gso_*' --candidates-dir results/new_geometry/perception --num-candidates 40 --headless --seed 0 --out results/new_geometry/eval
python tools/export_geometry_model_inputs.py --perception results/new_geometry/perception --out results/new_geometry/model_inputs
python tools/learn_geometry_ranker.py --runs results/new_geometry/eval --perception results/new_geometry/perception --out results/new_geometry/geometry_learning
```

对现有实验重新验证/汇总：

```powershell
python tools/summarize_expanded_objects.py
python tools/learn_geometry_ranker.py --runs results/scanned_objects/expanded/eval_a results/scanned_objects/expanded/eval_b results/scanned_objects/expanded/eval_c --perception results/scanned_objects/expanded/perception --out results/scanned_objects/expanded/geometry_learning
```
