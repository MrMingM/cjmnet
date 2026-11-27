# 数据、训练和评测协议审查

以 `main` 的 `8b37e7be756441b117203d2fc14cd88295ff5024` 为项目历史记录，根目录历史文件 2,911 行，SHA256 `9284660aa724bce3542ef55c0f499734f8008972e7b417744d0ca64d4d9a540d`。工作区另有两行 SSH 指引差异。重点核对第 45–48、50、52–53、67–71 节和 LR0/R1 的实际数据、训练和评分入口。海光 LR0 生效配置 SHA256 `4b8a3626d6fa94fd4ef841ba67dddb01f6030f2c964d0ed2d142c60eca8d59b9`。 [项目历史](../AI_CONTEXT.md) · [LR0 实验说明](../v2xr_lidar_radar_baseline/README.md) · [R1 合同](../v2xr_mdd_reproduction/REPRODUCTION_CONTRACT.md)

## V2X-R 数据及坐标

| 核对项 | 已冻结的 LR0 / R1-Fair 协议 | HRCP 公开证据与缺口 |
|---|---|---|
| 数据集及分割 | 仿真 V2X-R，8083 个训练协作帧，829 个配对验证协作帧。验证每种天气为同一组场景、车辆、时间戳 | 第 4.1 节同样使用 V2X-R，另在真实 V2X-Radar-C 上评测。表 1 未指明具体划分、文件版本、帧数与场景清单 |
| 雷达字段 | 仿真点文件是 `x y z rgb`。官方读取三个位置和颜色红通道作为第四个数值，使用本地数据的原值。工作输入没有独立速度字段 | 未公开实用字段及单位，4D 雷达名称不足以证明它将速度作为输入。两个数据集字段需分别核对 |
| 雷达合并 | 同场景、车辆、时间戳配对，数据发布时已在单车 LiDAR 坐标。加载器去车身后投影至主车，再过滤范围和视野。每车分别柱体化 | 公式先点级空间变换与合并、每帧编码一次。合并去重、文件字段、属性旋转、裁剪、截断顺序及整帧空雷达处理缺失 |
| LiDAR 预处理 | 先单车范围裁剪与去车体，再投影到主车并做相机视野过滤，随后按车划分点柱 | 本地编码、传中间特征，具体点云滤波、特征变换顺序与输入范围缺失 |
| 空间与协作 | 输入柱体网格 `[-140.8,-40,-3,140.8,40,1]`，横向光栅间距 0.4 m。用主车坐标处理观察，超过 70 m 排除，配置有效最大车辆槽 7，未开启异步延迟 | 论文给出**评测**范围 `x∈[0,140]`、`y∈[-40,40]` 和 70 m。输入体积与裁框边界规则待核，不能从评测范围推断输入网格或车数槽上限 |
| 视野 | 主车相机视野过滤点，再用实际 LiDAR 或 Radar 框内点筛选双模态真值。最终框还有原生裁边 | 论文说明在主车相机视野内计分。未公布点和框的视野判断规则，也未说明双模态框内点筛选 |
| 天气 | 逐车独立 Clean 4/7 与 Fog 3/7 抽样，Snow 留作评测。Fog 文件 `_fog_0.060`，Snow 验证文件 `_snow_2.5_2.0`，对应车的原雷达文件三天气共用 | 表 1 给 Clear、Fog、Snow 分数。训练天气、增强、配对方式和模拟强度未交代 |

来源为 [HRCP 第 3.1、4.1–4.3 节](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.pdf) · [已冻结 V2X-R 源码](https://github.com/ylwhxht/V2X-R/tree/f3ebbad95561444a53a17358735b0f0dc4ba89f7)。

## 网络训练及计分

| 核对项 | LR0 / R1-Fair | HRCP 证据与缺口 |
|---|---|---|
| 点柱和主干 | `[0.4,0.4,4]` m，最多 32 点/柱，训练最多 32,000 柱、验证最多 70,000 柱。各车两路分列编码，再走 3 层尺度的 AttFuse，细节见模型对照 | 多模型均声明采用 PointPillar、0.4 m 水平分辨率。未给垂直区间、点/柱容量、主干层数、通道和两路输出步长 |
| 分类与回归 | 分类焦点损失 1、平滑绝对误差损失 2。代码分类 `alpha=0.25,gamma=2`，回归平滑系数 `1/9`，含角度正弦差；R1 另有官方去噪损失 | 论文公布式 (13)、同类检测损失和权重。焦点参数、平滑系数、锚框、方向处理及归一化待核 |
| Adam 与学习率 | `0.002`，权重衰减 `0.0001`，`eps=1e-10`，默认动量系数 0.9、0.999。里程碑 10 和 15，乘 0.1，沿用现有调度调用 | `0.001`，动量系数 0.9、0.999。权重衰减、eps、调度、预热未给 |
| 批大小、时长与选模 | 1 张海光卡，各批 8 帧，20 轮，每轮 1010 次 Adam 更新，共 20,200 次。随机初始化、训练种子 20261017。每轮按完整 Clean O AP70 选模 | 论文用 8 张 24 GB RTX 3090。每卡/全局批量、轮数、训练预算、初始化、随机种子和选模均未给 |
| 后处理 | 分数须大于 0.20，旋转框去重阈值 0.15，原生候选上限逻辑。检测平均精度 AP 用鸟瞰平面框重叠，官方原函数使用逐帧分数顺序和 VOC2010 插值 | 论文给出三维检测任务及平均精度的三个重叠阈值。框重叠计算用鸟瞰还是体积、排序、去重复、分数阈值未知 |
| O / O* / F | 0.3、0.5、0.7 三阈值。O 按天气真值并跳过返回 None 的帧；O* 同一天气真值并计这些帧为零预测；F 固定双模态 Clean 真值并计零，三天气每种 6235 个目标，逐帧核对目标 ID 与几何 | 没有 O/O*/F 定义，未说明 None 帧、天气真值还是固定真值、参与目标数及目标身份 |
| 位姿扰动 | LR0 与 R1-Fair 主比较按冻结数据与位姿 | HRCP 第 4.3 节单独描述高斯平移/航向扰动，表 2 档位 0.1 至 0.5。正文与表头的符号和单位对应需要确认，不能直接用作训练增强参数 |

LR0 配置列有翻转、旋转和缩放，但当前双模态中间融合的协作帧读取与单车处理路径没有调用 `augment()`。可确认执行的输入随机性包括天气抽样与点顺序打乱。若取得 HRCP 的配置，需要同时找到实际调用位置。

来源为 [HRCP 第 3.4、4.3–4.5 节](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.pdf#page=6) · [LR0 评测入口](../v2xr_lidar_radar_baseline/metrics.py) · [R1 固定真值检查](../v2xr_mdd_reproduction/evaluation.py)。

## HRCP 表 1 中的 MDD 能否与本地 R1 对齐

**无法核实同一划分、同一优化更新预算或相同的计分脚本。** HRCP 第 4.2–4.3 节声明通过通用协作框架改造对照、使用通用主干及训练设置。表 1 未给 MDD 变体、作者权重或重训练权重哈希，未列出相同训练帧和测试帧清单，未给扩散及损失调用配置。V2X-R 作者公开的 AttFuse+MDD YAML 为 batch 2、30 轮、每 4 轮验证，而本地 R1-Fair 是 LR0 的 batch 8、20 轮统一约定。数值差别可作来源识别，无法单靠分数倒推出具体是哪项协议不同。 [HRCP 表 1](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.pdf#page=7) · [原 MDD 配置](https://github.com/ylwhxht/V2X-R/blob/f3ebbad95561444a53a17358735b0f0dc4ba89f7/opencood/hypes_yaml/V2X-R/L_4DR_Fusion_with_MDD/V2XR_AttFuse.yaml)

| 来源与口径 | Clean/Clear @0.7 | Fog @0.7 | Snow @0.7 |
|---|---:|---:|---:|
| HRCP 论文表 1 的 HRCP | 84.07% | 66.04% | 76.63% |
| HRCP 论文表 1 的 MDD | 79.21% | 59.52% | 63.31% |
| V2X-R 原论文表 5 的 AttFuse+MDD | 81.96% | 68.64% | 66.86% |
| 海光 LR0，固定真值 F，829 帧/天气 | 70.349% | 47.640% | 48.631% |
| 海光 R1-Fair 正式最终成绩 | 待完成 | 待完成 | 待完成 |

HRCP 表内的相对差值只按该论文报告的比较解释。统一协议实验先锁定逐帧输入及同一份真值，再独立报告结果。真实 V2X-Radar-C 的范围、标注类别与指标另行审查，当前海光数据验收只覆盖 V2X-R。 [V2X-R 原论文表 5](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_V2X-R_Cooperative_LiDAR-4D_Radar_Fusion_with_Denoising_Diffusion_for_3D_CVPR_2025_paper.pdf) · [V2X-Radar-C 数据和基线](https://github.com/yanglei18/V2X-Radar)
