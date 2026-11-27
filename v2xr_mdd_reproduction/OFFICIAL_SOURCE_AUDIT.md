# V2X-R MDD 源码审查

源码锁定到 [作者提交 f3ebbad95561444a53a17358735b0f0dc4ba89f7](https://github.com/ylwhxht/V2X-R/tree/f3ebbad95561444a53a17358735b0f0dc4ba89f7)。逐文件从 GitHub 取得文件对象哈希，与仓库内归档的原始字节核对，再计算下列 SHA256。海光只读抽查的八个核心文件均匹配。启动时逐项核对表内文件和 LR0 已冻结的环境，差异记录到输出目录的 `SOURCE_DIFF.json`。

| 官方文件 | SHA256 |
|---|---|
| `opencood/models/point_pillar_intermediate_lrf_MDD.py` | `76af0bc4dd0d80456e656008582fae0e040edfde4ca4c0b2c3993b00a644ffb4` |
| `opencood/models/mdd_modules/radar_cond_diff_denoise.py` | `c26b74eadae7342e33216cf2445c9f400e7b095466f19f7049e8011a900f7390` |
| `opencood/models/mdd_modules/unet.py` | `442aa5817a0ee3e6bd9c1f5ba9ff91cc6d6cc7bbc7cc0d2c333a557a39155218` |
| `opencood/utils/MDD_utils.py` | `9990d3e471b0ea015432ac480d886a11606c86aeeda9592dd6f6efe85d4c2751` |
| `opencood/models/attresnet_modules/self_attn.py` | `1e83d7e1236bcbb31cefa29bbf357e7587486d0aaef253aeb47ae408280ddf6a` |
| `opencood/models/attresnet_modules/auto_encoder.py` | `9cbadbeef24f4e81813a68e6ef87c626549d82f6d3e9799dbe580306a92b3bff` |
| `opencood/models/common_modules/att_bev_backbone.py` | `c068f5504d6ab57a2da76087d3b2aad9c7c79e90c05e9af81def67b13cdcca6e` |
| `opencood/loss/point_pillar_loss_mdd.py` | `f210869e63b0d830196fac1309964734ede154d07c2620bfbebbe9c5d0d5bd77` |
| `opencood/hypes_yaml/V2X-R/L_4DR_Fusion_with_MDD/V2XR_AttFuse.yaml` | `c87640ad04fa875614592184a8fb85d32a2fc6a54d8eefeb752811bd7a5af9f4` |
| `opencood/data_utils/datasets/opv2v/basedataset.py` | `bfa40edc0682707ed714676a6fe9c8d05e1fb71afb9f4bf0dd99c9d8db1443a2` |
| `opencood/data_utils/datasets/opv2v/intermediate_fusion_dataset.py` | `34f4b69517616d29fe53dacc879e68bd9063e8b35bf949d6fc6ab73696c2118f` |
| `opencood/utils/pcd_utils.py` | `9c515596dcf7da7a7c8d00a09599df554eeb0a746ac20af4142d2d232c54b15b` |
| `opencood/data_utils/pre_processor/sp_voxel_preprocessor.py` | `9359c344cee1722abcae6eb95b21de06bed33669fbd26c45665a96d6c121c5de` |
| `opencood/tools/train.py` | `b9674d0597ccaf3d99b51c8b10c09082f4f4af35066267687653d8ea2c33938b` |
| `opencood/tools/inference.py` | `8e83181d7876f3490446baa3acf165a3726bbcf6490d24ada9becaec63e07fb2` |
| `opencood/tools/inference_utils.py` | `a10a65a6174f98edf09163844fa129e7ef31252d2e430602470dcdcd71b141e7` |
| `opencood/utils/eval_utils_opv2v.py` | `9b81d2bb3b8e7fa00884fe5ebd5e2b6263f58c0eb58ca801ddba533bd74babce` |
| `opencood/models/point_pillar_intermediate_lrf.py` | `fb89eed34bd9ff0f9d1fe565312c4e7f85487957d546bd8397245a1263dc8ce4` |
| `opencood/hypes_yaml/V2X-R/L_4DR_Fusion/V2XR_AttFuse.yaml` | `296a37a15a779f60d7903990cde270a533fa09d5002f69e492b356dfd74ac6ae` |

## 模型

直接构建官方 `PointPillarIntermediateLRFMDD`。两路点柱各生成每车 64×200×704 的鸟瞰图。扩散将 LiDAR 特征加高斯噪声，网络接收拼接的 64 通道 Radar 与 64 通道带噪 LiDAR，并接收扩散步的正弦编码。使用官方 `DiffusionUNet`，两级、基础通道 8、每级两个下行残差块、中央两个残差块和对应上行跳接。官方配置的注意力位置 16 与内部用于选配的分辨率 128/64 均不匹配，中央也没有启用注意力。作者保留的 `Denosier` 交叉注意力类没有实例化。跨车 AttFuse 在其后的官方三个尺度使用注意力。

训练逐车分别运行三步，推理同帧各车批量运行，步数依次为 2、1、0。步 2、1 按官方后验均值、方差与噪声更新，步 0 直接输出预测的原始特征。网络最后输出 64 通道。检测模型用原 LiDAR 的逐元素非零位置保留去噪输出，再与原 Radar 拼接。源码固定线性方案的端点 0.005 和 0.05，工具函数在两个端点的平方根之间等距采样再平方。YAML 记录的 0.0005 和 0.02 没有被该构造器读取。R1 以实际执行路径为准。

训练的 `torch.stack(...).squeeze()` 在仅剩一车时也会挤掉车辆轴。官方检测前向紧接着用四维图做掩码，PyTorch 会把该轴广播回来。R1 保留这段原样代码，验收检查整个检测模型输出仍有车辆轴。

## 去噪目标与空输入

原始或雾天 LiDAR 由官方逐车随机抽样选定，Open3D 读点和颜色。红色为输入强度，绿色精确等于零的点进入 `de_lidar_np`。这批点走官方乱序、范围裁剪、去车身、投影、视野裁剪和点柱化，成为 `processed_de_lidar`。共享 LiDAR 编码器先在 `no_grad` 下生成监督图，保留训练状态和批归一化更新。检测模型返回的 `gt_feature` 不接收梯度。

R1 只在训练启用监督。原读取函数在验证也会读取绿色并创建筛选数组。适配在实例内把验证分支改为只读取前向所需的点和红色强度。评测模型只接收两路点柱、车辆分组和推理种子。官方检测后处理和计分继续读取检测真值。训练时核对标签形状与合法范围，逐车记录标签筛选数量，并在进入点柱化前后抽样验查。

`get_item_single_car` 有三处跨模态补点和三个随机补点循环。适配移除去噪支路复制 Radar 及两种输入互相复制的分支，保留 LR0 的空输入策略。点柱为空的车辆留在原槽位，输入或目标特征置零。只有去噪点乱序用到的 NumPy 随机状态在调用后恢复，使新分支的 shuffle 不消耗 LR0 检测路径的 NumPy 随机数。主训练沿用 LR0 的随机抽样流程和种子，官方 MDD 构造会改变同种子下共享模型的初始化随机数位置，样本具体顺序也可能随之改变。

## 损失和评测随机性

训练使用官方 `PointPillarLossMDD`。分类为带焦点加权的二分类损失，系数 1。框回归只计正样本，使用角度正弦差和 Smooth L1，系数 2。去噪项按通道求平方差之和，再对车辆及空间求平均。通用训练入口把 epoch 写进输入字典，调用损失时仅传预测和检测标签，故去噪权重始终使用默认 `epoch=1`，即 `1.5 * (1 - tanh(1/4 - 5))`。分类、回归和去噪一起反传，干净目标分支无梯度。验证记录检测损失，调用同一个官方类时只传检测头输出，避免其按 `pred_feature` 存在与否误读缺失的 `gt_feature`。

评测对同一帧和同一种子固定扰动，三种天气共享该帧的种子。原加载器会打乱点顺序，实际验证点柱会随加载进程的随机种子变化。R1 给各评测加载进程提供固定的独立种子，比较不同扩散噪声时使用同一批点柱。每轮 Clean 选模固定同一套扰动。正式选择后保留主种子与另两套预先指定的随机种子，并报告全部结果及波动。

未训练好的 smoke 权重会产生大量候选框。36 帧验收中，两个框的平面外接矩形分离时直接给零重叠；其他情况调用原作者重叠函数。原排序、检测框过滤、去重与匹配流程照常执行，并额外用同一真实 Clean 帧与全部原生计算逐框核对。正式评测全部走原生重叠函数。
