# M2：新增 GSO 资产与桌面资格检查

日期：2026-12-14。本文记录资产获取与几何检查，不是抓取性能结论，也不冻结测试协议。

## 固定输入与范围

- 新物体名单：`dual_arm_example/results/gso_shortlist_v2/shortlist.json`，在新物体抓取标签产生前按元数据选定。
- 上游：`kevinzakka/mujoco_scanned_objects`，固定提交 `6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c`。
- 清单：`dual_arm_example/results/gso_assets_v2/transfer_manifest.json`，70 个模型、2,450 个文件，约 105.9 MB。暂定类别为 electronics 9、tools 13、containers 16、household 16、toys 16；名称分类仍需视觉复核。
- 获取过程按 Git blob SHA 去重，通过连接器获取原始 base64；导入时逐文件验证 blob SHA、长度和 SHA-256，拒绝 LFS 指针。原有资产与已完成实验目录保持只读。
- 质量、摩擦是仿真假设：总质量 0.20 kg，物体 friction 为 `[1.2, 0.02, 0.002]`。使用原始尺寸，不按抓取成败调整形状、比例或姿态。

## 预先固定的检查

`tools/qualify_new_gso_assets.py` 复用已验证的 20 cm 高桌面与机器人初始姿态，在独立目录生成适配 XML。全量检查沿用已通过 3 个模型冒烟检查的阈值：

| 检查 | 阈值 |
|---|---|
| 原始碰撞几何最大尺寸 | 0.06–0.60 m |
| 初始及沉降后机器人到桌面的间隙 | 至少 2 mm |
| 初始及沉降后机器人到物体的间隙 | 至少 2 mm |
| 桌面支撑 | 有真实支撑接触，底部距桌面不超过 3 mm |
| 桌面边界余量 | 至少 5 mm |
| 沉降后线速度 / 角速度 | 不超过 0.01 m/s / 0.05 rad/s |
| 状态与质量 | 状态有限，总质量为 0.20 kg |

检查失败的物体保留在报告与渲染页中，不根据抓取成功率排除物体。静态检查通过不代表可达、可抓或能稳定抬升。原始多部件扫描被建模为刚体，不能据此声称具备真实关节或柔性动力学。

`tools/render_gso_asset_review.py` 输出全部物体的 MuJoCo 原始模型图。每张图适配相机距离，尺寸用毫米标注；不同图片中的显示大小不能用于比较物理尺寸。

`tools/review_gso_families.py` 将新增物体与已见的 10 个开发物体一起做几何邻近复核。归一化顶点距离与保守名称分组仅提示可能近重复，不是重复证明，不自动合并所有外形相似的杯、碗、盒子，也不自动划分测试组。

## 执行与验证

所有命令在 `dual_arm_example/` 下运行；完成目录不得复用。全量静态检查单次预算为 1,800 秒。

```powershell
python tools/materialize_gso_assets.py --root results/gso_assets_v2 --cache C:\Users\gaoqi\AppData\Local\Temp\gso_assets_v2_transfer --ingest
python tools/qualify_new_gso_assets.py --assets results/gso_assets_v2 --template results/tabletop_geometry_v2/scene_gso_box.xml --out results/gso_geometry_v2
python tools/render_gso_asset_review.py --assets results/gso_assets_v2 --qualification results/gso_geometry_v2 --out results/gso_asset_review_v2
python tools/review_gso_families.py --qualification results/gso_geometry_v2/manifest.json --previous results/tabletop_geometry_v2/manifest.json --out results/gso_family_review_v2
```

本轮已通过 52 项 unittest discovery 测试及 `tests/test_core.py` 的 13 项测试；其中 9 项覆盖新增资产导入、哈希拒绝、原始文件保护、静态摆放检查和几何复核。核心测试的两次候选执行属于临时冒烟验证，不计入论文统计。

## 全量结果

| 项目 | 结果 |
|---|---:|
| 原始文件完整性校验 | 2,450/2,450，通过 |
| 新增物体静态资格 | 70/70，通过 |
| 已有开发物体加新增静态代理 | 80 个 |
| 全量静态检查耗时 | 16.46 s，不含文件获取及预先哈希检查 |
| 沉降后机器人到桌面的最小间隙 | 36.97 mm |
| 沉降后机器人到新物体的最小间隙 | 91.90 mm |
| 新物体最小桌面边界余量 | 78.91 mm |
| 新物体最大沉降线速度 | 0.0463 mm/s |
| 新物体最大沉降角速度 | 0.000929 rad/s |
| 几何邻近复核 | 80 个模型，286 对提示候选 |
| 新物体预览 | 70 张单图，6 页汇总图，全部已查看 |

这里的 70/70 是逐模型检查结果，不是随机样本估计，不提供成功率置信区间。机器人与桌面的间隙只描述初始和沉降状态，不代表整条抓取轨迹无碰撞。

结果分别保存于 `results/gso_assets_v2/asset_integrity.json`、`results/gso_geometry_v2/manifest.json`、`results/gso_asset_review_v2/manifest.json` 和 `results/gso_family_review_v2/manifest.json`。均带独立运行配置与输入哈希。

## 视觉资格复核：不能直接把静态合格数当成基准规模

查看全部六页后，新增 `config/gso_asset_review_v2.json` 记录语义范围判断。所有判断发生在新增物体抓取标签产生之前：

| 疑点 | 物体 ID 后缀 | 数量 |
|---|---|---:|
| 同一扫描包含多个可独立移动的部件 | 002、005、027、049、064、070 | 6 |
| 主体为软质午餐包 | 052、056、066 | 3 |

例如 `gso_m2_002` 同时包含锤球玩具架与分离的锤子，`gso_m2_070` 包含数辆分离的工程车。将这些扫描整体焊接为一个刚体会人为引入真实物体没有的连接。三个午餐包则不能代表实测刚体材料。它们仍完整保留在原始资产、静态检查和渲染报告中；语义标记不是按抓取失败删除数据。

因此，目前有 **61 个未标记的新刚体扫描代理，加上 10 个已有开发物体，共 71 个暂定物体**。这也不等于最终合格数：单视角只能做初步视觉判断；包装盒、线缆、铰接工具等仍使用锁定刚体近似。要维持原计划的 80 个主实验物体，应在任何新抓取标签产生前，按既定储备列表补充资产并重复相同检查；不能悄悄降低门槛。

视觉复核也纠正了名称分类的偏差：两套锤击玩具属于 toys；牙刷、标签带、游戏和口香糖的扫描实际为包装盒，暂归 household。原始元数据清单保持不变，修正在独立 review 文件中记录。

近重复复核提示 5 个保守产品家族。两个新 Razer 鼠标与已见的 `gso_mouse` 应保持在同一开发侧；相同产品系列的方盘、标签带包装和直发器不应跨组。圆盘、碗等形状相似的候选还需进一步核对；不能把归一化顶点距离当作重复证明。

M2 尚未冻结。剩余工作为语义范围处理及补充、近重复家族定稿、分层划分，以及接触混合后的摩擦和 solref 随机化、实验预算。已见的 10 个物体始终留在开发组；测试种子 4001–4005 保持禁用。此次没有执行新增物体抓取，也没有拟合新模型。

![新增物体预览第一页](../dual_arm_example/results/gso_asset_review_v2/review_page_01.png)
