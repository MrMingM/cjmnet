# 恶劣天气下的跨车观测与中心投票实验

四组实验都从历史逐点监督模型 S1 的第三轮权重开始。M0 使用可靠度加权质心，M1 加入浅层跨车回注，M2 用自车观测投票，M3 同时使用回注和多车投票。四组保留官方三尺度跨车融合。主比较固定使用第六轮。

代码通过官方激光雷达模型的实例钩子接入，训练数据、历史权重和官方运行环境沿用服务器上的版本。源文件清单记录新代码和只读依赖的哈希。部署包安装在项目根目录，结果由独立输出目录接收。

| 设置 | 用途 |
|---|---|
| `GPU_LIST` | 四个物理卡号按 M0、M1、M2、M3 顺序分配。单组可指定一张卡 |
| `M03_OUT` | 独立结果目录，默认家目录下的 `cjm_logs/gspr_observation_guided_center_reconstruction` |
| `M03_P4_ROOT` | P4 的结果根，应含 `pilot/p4b_S1`、`pilot/pair`、`pilot/p4c_S1` 等已完成记录。默认从已有 GEC 预检定位 |
| `PYTHON` | 海光 OpenCOOD 环境的 Python |
| `MODE` | `preflight` 核验来源、配对和算子，`smoke` 运行短流程，`train` 运行正式训练，`eval` 评测，`report` 汇总四组，`all` 串起全部阶段 |
| `RESUME` | 设为 1 时校验同一合同并复用已提交的轮次和评测帧 |
| `VARIANT` | 默认四组，可指定 M0、M1、M2 或 M3。四组均完成后生成综合报告 |

总日志是 `run_all.log`，每个工作进程另写 `logs/`。各组的物理卡、进程号、结束原因写入 `RUN_STATUS.json`。训练进度和最近的完整检查点见各组 `TRAINING_STATUS.json`。未完成轮次从该轮开始重放。

## 结果回传

- 根目录下的 Markdown、CSV 和 JSON 包含提交状态、分组检测指标、场景差值、精确率与召回率曲线、教师监督、理论通信量和研究判定。
- `historical/` 和 `preflight/` 的 JSON 包含 S1 的来源、训练校准样本、晴天配对哈希及锁定配置。
- `smoke/` 和 `train/` 的 JSON 及各轮 `samples.jsonl.gz` 记录梯度、参数更新和实际学生输入。每个训练批次的回执包括重采样、车辆顺序和天气。
- `evaluation/` 的合同、索引、完成标志和 `frames/*.json` 是完整检测回执，含框、分数、固定目标身份、来源统计和输入哈希。
- `logs/` 与总日志用于定位异常；每轮 `weights.pth` 和 `state.pth` 用于本机服务器上的复现和恢复。回传指标和回执时可省略这两类大文件。

[方法与已有研究](METHOD_DESIGN.md) · [训练、评测与验收合同](EXPERIMENT_PROTOCOL.md)
