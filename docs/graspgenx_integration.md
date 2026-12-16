# GraspGen-X 接入进展（2026-12-11）

已经完成可选适配器、真实 MuJoCo 夹爪 FK 标注、10 个物体的点云请求和转换测试。
**已经完成 10 个物体的网络推理、配对碰撞预筛选和三组仿真对照。** 默认 sensing 继续使用原有方法。
新增筛选主要减少无效/碰撞尝试，成功数仅小幅增加，物体覆盖面没有扩大；
最新结果与复现见 [双臂配对筛选报告](pair_collision_screening.md)。下方是首次杯子接入的历史记录。

## 首次实测：杯子（纽约时间 2026-12-11 晚）

用户在本机终端完成安装后，已验证独立环境的 torch 2.9.1+cu128、CUDA 运算及两个官方权重。
模型 revision 为 `7c834043c11a11417e31d6d5ea9355801e40a2c1`，生成器 epoch 736、判别器 epoch 1056。
ZMQ 服务成功加载模型并监听本机端口，但客户端 120 秒后报 `Again: Resource temporarily unavailable`；
根因尚未确定。已停止该服务，改用同进程调用官方 eager planner，成功完成真实推理。
没有更改或复制 upstream 模型实现，没有改用规则候选代替网络输出。

| 项目 | 结果 |
|---|---:|
| 网络 single predictions | 100 |
| 置信度 ≥ 0.35 | 48 |
| 几何过滤/NMS 后 single grasps | 23 |
| 双臂候选 / 实际试验 | 29 / 29 |
| 成功 | 15 / 29 = 51.7% |
| 之前规则方法，同物体同执行配置 | 32 / 40 = 80.0% |
| 双夹爪互撞导致失败 | 11 |
| 其他失败 | 丢失接触 1、左臂无接触 1、无接触 1 |

仿真使用原 Python 3.14 / MuJoCo 4.0 执行环境与 `collision_aware.yaml`，seed=0，
与旧规则结果使用相同成功判定。29 个试验共 145 个阶段记录；成功试验无检测到的不允许穿透。
候选 22 已重新回放确认成功：抬升 0.3021 m、保持 2.0 s、contact_ratio=1.0，
无检测到的双臂/环境违规碰撞。结果和图位于：

- `results/scanned_objects/graspgenx_cup_local/`：原始模型响应、输入 hash、29 个候选、姿态检查图。
- `results/scanned_objects/graspgenx_cup_eval/`：完整候选和阶段 CSV、comparison.json、failure_counts.csv、成功回放图及指标。
- `results/scanned_objects/graspgenx_cup/`：先前通信超时的失败记录，不是成功推理目录。

这是单物体、小样本、不同候选数量的接入验证，不能作为跨物体性能结论。初次推理固定了 Torch CPU/CUDA
seed=0，未显式固定 NumPy/Python RNG；后续本地运行已经增加三者的种子设置，仍不保证跨环境逐位复现。
几何过滤会沿闭合轴重新居中 TCP，最大位移约 34.7 mm，网络置信度没有重新计算；模型输出与实际执行候选
之间的这一变化也应在后续优化中检查。失败集中在夹爪互撞，提示应先改进双臂配对的几何兼容性，而非调高模型分数。
因此首次接入时未替换默认 sensing；后续 10 物体对照见本页顶部链接。

本次新增同进程 backend 和检查图工具；适配器 5 项回归测试通过，原始响应可离线重放，避免重新采样改变实验。
以下命令在**仓库根目录**执行，不需要额外服务（已完成的输出目录请勿覆盖）：

```powershell
& .graspgenx-venv/Scripts/python.exe dual_arm_example/tools/setup_graspgenx.py cup --out dual_arm_example/results/scanned_objects/graspgenx_cup_next
& .graspgenx-venv/Scripts/python.exe dual_arm_example/tools/inspect_graspgenx.py --run dual_arm_example/results/scanned_objects/graspgenx_cup_local
```

`setup_graspgenx.py cup` 默认 `--backend local`；远程服务方案仍可显式选择 `--backend server`。
下方安装前记录保留用于排障，缺少依赖/权重的描述已被本节最新实测替代。

## 本机环境准备进展（12 月 11 日晚，纽约时间）

已实际建立独立 `.graspgenx-venv`，Python 3.12.16。显卡为 RTX 5060 Laptop，
显存 8151 MiB，驱动 617.71。新环境目前为空，**CUDA PyTorch、模型和依赖尚未安装**。
当前执行进程对 github.com、pypi.org、download.pytorch.org、huggingface.co 均 DNS 失败。
离线依赖安装也因缓存没有 msgpack 而失败。

新增 `dual_arm_example/tools/setup_graspgenx.py`，提供 `check/install/serve/cup` 四个动作。
已执行 check 和 install：均按预期报告未就绪/网络不可用，install 在下载前终止。
脚本语法检查通过；完整在线安装、模型加载和 GPU 推理仍未验证。
最新检查保存在 `dual_arm_example/results/scanned_objects/graspgenx_setup/readiness.json`。

安装脚本将固定源码 commit、选择 PyTorch 2.9.1 CUDA 12.8、安装推理/仿真客户端依赖，
下载 `release/` 模型并记录 Hugging Face revision、文件大小与 SHA256，最后检查 CUDA 矩阵运算。
PyTorch 版本/索引依据[官方历史版本页](https://pytorch.org/get-started/previous-versions/)。
下载内容和源码位于被 git 忽略的 `.graspgenx-runtime/`；原仿真 Python 不变。
仅使用自定义 sweep 参数，因此不下载全套官方夹爪资产；服务端不预加载命名夹爪。
Windows 兼容性及 8 GB 显存是否足够，仍需真实启动验证，不能由显卡检测推断。

请在本机能联网的 PowerShell、**仓库根目录**运行一次安装：

```powershell
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/tools/setup_graspgenx.py install
```

安装成功后，第一个终端启动服务（前台运行，绑定本机 127.0.0.1）：

```powershell
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/tools/setup_graspgenx.py serve
```

待服务完成模型加载，在第二个终端仅推理杯子，先用 100 个 single predictions：

```powershell
& 'C:\Users\gaoqi\AppData\Local\Python\bin\python.exe' dual_arm_example/tools/setup_graspgenx.py cup
```

输出为 `dual_arm_example/results/scanned_objects/graspgenx_cup/`。先检查姿态和候选，
再执行仿真；这一步不会自动启动全物体评估。重复运行需要 `cup --out` 指定新的目录。

## 接入范围

`dual_arm_example/bimanual_grasp/perception/graspgenx_bridge.py` 使用官方
`infer_object` ZMQ/msgpack 协议，不导入模型、不自动克隆权重。返回的世界系基座姿态
先转换为项目 TCP，再经过现有点云/地面过滤、NMS、双臂配对，输出评估器原生 NPZ。
模型置信度保留为 single score。几何过滤沿闭合轴的居中位移逐个记录，不会偷偷采样替代抓取。
使用 diffusion-only，以便把预训练候选生成与原规则方法直接对照；不混入 GraspMoE 的 OBB 分支。

| 定义 | 实测/实现 |
|---|---|
| 输入 | 现有 10 个 GSO 的感知点云，世界坐标，米，Z 向上 |
| 网络夹爪坐标 | X 为闭合方向，Z 为接近方向 |
| 项目 TCP | Y 为闭合方向，Z 为接近方向；相对基座 Z=0.130 m |
| 网络姿态转 TCP | `T_world_tcp = T_world_network @ T_network_tcp` |
| 实际指垫末端 | 开口状态相对基座约 Z=0.149074 m，不能当作项目 TCP |
| 开口/半开口间距 | 0.0860116 / 0.0430058 m |
| 半开口 FK | outer knuckle=0.410975 rad，inner finger=-outer/1.1，符合当前 XML 等式 |
| sweep 标注 | 当前碰撞指垫内表面在开口、半间距状态的 AABB；几何近似，未经网络效果验证 |

夹爪标注来自本项目 XML，**不是 NVIDIA 官方 Robotiq 标注**，也未证明与训练标注分布一致。
左右夹爪的 TCP 和 sweep 参数已经数值一致性检查。后续应核对 sweep 语义并查看网络抓取可视化。
现有局部几何过滤仍使用项目的近似 GripperGeometry；其默认值与物理指垫不完全一致。
执行阶段仍需 `collision_aware.yaml` 做真实 MuJoCo 碰撞、接触、抬升和保持检查。

每个请求包含点云 SHA256。离线导入时必须匹配原点云 hash，并提供服务端 metadata。
该 hash 能防止串物体/串点云，不能认证第三方模型输出的真实性；应保留可信服务器的原始响应。
空预测保持零候选，不作为仿真抓取失败率的分母。脚本失败以非零码退出，manifest 标记 failed。
已有候选的输出目录禁止覆盖，避免不同方法或残留文件混用。

## 已验证与当前阻碍

- `python tests/test_graspgenx_bridge.py`：4/4 通过，包括任意旋转下 TCP 偏移、非法 SE(3)、真实左右夹爪 FK、空结果不回退。
- `python tools/run_graspgenx.py --mode prepare`：10/10 输入完成，位于 `results/scanned_objects/graspgenx/`。
- 实际推理入口探测：退出码 1，明确报告缺少客户端依赖，记录在 `results/scanned_objects/graspgenx_environment_probe/manifest.json`，未生成候选。
- Python 为 3.14.7，torch 为 `2.14.1+cpu`，`torch.cuda.is_available()` 为 False。
- `pyzmq` 可导入；`msgpack`、`msgpack_numpy`、`graspgenx` 不可导入。
- 当前进程解析 `huggingface.co` 报 `socket.gaierror: [Errno 11001] getaddrinfo failed`，无法下载官方权重。

客户端自身不需要 GPU。运行推理还需要一个已加载官方权重的 GraspGen-X 服务，
可以是本机独立 Python 3.11/3.12 + CUDA PyTorch 环境，也可以是可达的远程 GPU 服务。
本次没有修改现有 Python/Torch 安装。

## 运行方法

在 `dual_arm_example` 下执行。先在能够访问依赖源的环境安装客户端依赖：

```powershell
python -m pip install -r config/requirements-graspgenx-client.txt
python tools/run_graspgenx.py --mode prepare
```

服务端按照官方仓库说明建立**独立环境**并下载模型：

- 源码：https://github.com/NVlabs/GraspGenX
- 模型：https://huggingface.co/adithyamurali/GraspGenXModel
- 夹爪资产：https://huggingface.co/datasets/adithyamurali/gripper_descriptions
- 协议：https://github.com/NVlabs/GraspGenX/blob/main/client-server/README.md

本次查阅 tree commit：`16349a5c5d5cea1da6c3b0541d60c8312f0b0db6`。
核对的 `graspgenx/serving/types.py` blob SHA：`1553379fe02cbb03012888788c1ca020f9a94528`；
`graspgenx/serving/zmq_client.py` blob SHA：`bd4b25af905542f13c0f6f25b21b24c0d632e325`。
本项目适配代码独立实现协议，未复制模型源码。服务端建议固定上述 commit；模型权重版本仍需运行时记录。

在服务端仓库环境启动 eager 服务（两个路径替换为实际位置）：

```powershell
python client-server/graspgenx_server.py --config <checkpoint_root>/release --assets_dir <gripper_descriptions>/assets --port 5556
```

`release` 必须是含 `gen/`、`dis/` 的目录；本客户端发送自定义 sweep 参数，不按名称选择官方夹爪。
服务端默认 eager fp32，不要求 TensorRT fast-inference。不要将模型依赖直接装进现有仿真环境。

服务器可用后，在本项目客户端执行：

```powershell
python tools/run_graspgenx.py --mode infer --endpoint tcp://127.0.0.1:5556 --num-grasps 300 --num-pairs 40 --out results/scanned_objects/graspgenx_inferred
python run_eval.py --config config/collision_aware.yaml --method visual --scenes 'gso_*' --candidates-dir results/scanned_objects/graspgenx_inferred --num-candidates 40 --seed 0 --headless --out results/scanned_objects/graspgenx_eval
```

远程服务器应通过用户已有的可信网络连接访问，将 endpoint 换为服务地址。
也支持导入本脚本保存的响应：

```powershell
python tools/run_graspgenx.py --mode import --responses results/scanned_objects/graspgenx_inferred --out results/scanned_objects/graspgenx_reimport
```

离线响应 NPZ 必须包含 `grasps(K,4,4)`、`confidences(K)`、`branch_tags(K)`（全部为 diff）、
`point_cloud_sha256`、`metadata`（JSON 字符串）。不要将 prepare 目录作为评估候选目录。

对照固定同一 10 物体、0.20 kg 假设质量、原尺寸、seed=0、最多 40 对候选及相同抬升/保持/碰撞标准。
现有规则方法为 149/328 成功；剪刀零双臂候选单独记录。模型置信度未校准，默认阈值 0.35 只作为初始配置，
调参需要独立开发集。先检查候选覆盖率，再统计执行成功率；未跑网络前不能推断成功率会提高。
