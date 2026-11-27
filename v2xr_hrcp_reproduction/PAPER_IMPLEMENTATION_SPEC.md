# HRCP 论文计算规范

下表的 A 表示论文给出可直接检验的定义，B 表示计算主线明确、仍有工程选项，C 表示缺少会改变结果的具体实现。形状用 `B` 表示协作帧数，`H×W` 表示主车坐标系下鸟瞰网格，`C_l`、`C_r` 表示两路通道数，`D` 表示增强模块的中间通道数。字母代表约束，作者的数字待核。依据为论文第 3–4 节、图 2（PDF 第 3 页）、图 4（第 5 页）、图 6（第 6 页）。 [正式 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.pdf)

## 混合协作与目标定义

| 公式或位置 | 计算 | 等级 |
|---|---|---|
| (1)，图 2 左 | 每车用共享的激光雷达编码器算 `F_i^l = Enc(X_i^l)`。车与车共享该激光雷达编码器 | A |
| (2)，图 2 右上 | 主车收集邻车原始雷达点，把它们变换到主车坐标，与主车点云合并，再对每个协作帧编码一次，得到 `F_A^r = Enc(merge(X_i^r,{X_(j→i)^r}))` | A，合并细则见 C02 |
| (3)，图 2 右上 | 主车接收邻车已编码的激光雷达中间特征，再做跨车融合，`F_A^l = AgentFusion(F_i^l,{F_(j→i)^l})` | A，实际网络与特征对齐见 C01 |
| (4)，图 2 右下 | 已各自聚合的激光雷达和雷达在同一主车鸟瞰网格交给模态融合，`F_A^M = ModalFusion(F_A^l,F_A^r)`，随后检测头输出框 | A，实际特征层与网格见 C01/C03 |
| (5)–(6) | 把两路输入解释成理想特征的天气退化视图和稀疏视图。期望融合输出接近理想特征，第 3.4 节只用目标检测损失 | A |
| 第 4.3 节 | 以主车为中心，70 米以外的车辆退出协作。公式允许可变车辆数，图示只展示例子，未给车辆上限、同距离排序、时间对齐容差或掉包规则 | A（半径），C02（边界细节及接口） |

点变换可写成齐次坐标 `p_ego = T_(j→ego)·p_j`，属于实现接口约束。论文未给变换构成、坐标轴约定、雷达强度或速度属性变换、去重、保留点顺序和点柱截断。两条支路使用同一个 `Enc` 符号，正文仅明确激光雷达编码器在车辆间共享，跨传感器权重绑定待核。第 4.2 节对 InterFusion 和 L4DR 的多车化提到自注意力，第 (3) 式本身没有给出 HRCP 的激光雷达融合层、具体注意力变体和对齐顺序。 [正式 PDF 第 3.1、4.2 节](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.pdf#page=3)

## 双向跨模态门控（BCMG）

```text
(7)  G_l = sigmoid(Conv3×3_r→l(F_A^r))
     G_r = sigmoid(Conv3×3_l→r(F_A^l))
(8)  Lg  = G_l ⊙ F_A^l
     Rg  = G_r ⊙ F_A^r
```

图 4 明确每个方向一次 3×3 卷积，接 Sigmoid，再与**另一模态**逐元素相乘。两图使用门控前特征生成，任一门控结果都不反馈到另一条门控。输出 `Lg:[B,C_l,H,W]`、`Rg:[B,C_r,H,W]`。如果门控逐通道输出，卷积对应 `C_r→C_l` 和 `C_l→C_r`，如果门控压成单通道，门控图必须能广播到目标支路。论文没有公布这两个卷积的实测输入输出通道、分组、偏置、步幅或填充。保持空间尺寸且使用常规卷积时，步幅 1 和填充 1 是可检验的工程选择。图里只画了 Sigmoid，其他归一化或激活维持未知。**B**。 [图 4，公式 (7)–(8)](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.pdf#page=5)

## 自适应特征增强（AFE）

| 顺序 | 公式、形状与残差 |
|---|---|
| (9) | 按公式顺序沿通道连接 `[Lg,Rg,F_A^r]`，形状为 `[B,C_l+2C_r,H,W]`。原始雷达图绕过门控后再次进入拼接。经 `f_emb` 投影为 `E:[B,D,H,W]` |
| (10) | 在 `H,W` 上做全局最大池化，每个通道得到标量。经一维卷积、Sigmoid 得通道权重 `s`，其有效广播形状为 `[B,D,1,1]` |
| (11) | 先按通道乘权重，再与注意力前特征相加，`A = E + E⊙s`，形状仍为 `[B,D,H,W]` |
| (12) | `f_out(A)` 投影到与 `Lg` 相容的尺寸，`F_A^M = Lg + f_out(A)`。主残差基底是门控后的激光雷达图 |

复看图 6 可见，最下方的 `Lg` 一分为二，同时接入拼接结点和最终加法。图例把注意力内的 K 标为 **1×1 Conv**，式 (10) 写作 **Conv1D**。如果把池化结果排为 `[B,1,D]`，长度轴卷积可以混合相邻通道。如果排为 `[B,D,1]`，一阶卷积可以在通道维做全通道混合。两种操作的参数量和作用均可能不同。论文未说明实际操作轴、核宽及所谓“稀疏”是否有显式筛选，公式只写了连续权重。图中的 1×1 标记位于注意力框内，`f_emb` 和 `f_out` 没有标卷积核尺寸、归一化或激活。**A** 为接线和两条残差，**C** 为精确算子实例（C04、C05）。 [图 6，公式 (9)–(12)](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.pdf#page=6)

## 检测头与损失

第 3.4 节各用一个卷积块输出分类和回归。式 (13) 为 `loss = 1×focal_loss + 2×smooth_L1`，权重取第 4.3 节数值。没有潜在理想特征的直接监督项。锚框、类别、回归编码、角度处理、正负样本和损失归一化需核（C06）。表 4 的两种去模块消融未公布替换接线，尤其缺少去 AFE 后如何合并两路门控图（C10）。 [正式 PDF 第 3.4、4.3、4.5 节](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.pdf#page=6)
