# A1–A5 天气缺失观测与跨车融合干扰

本包用于已有 V2X-R 官方配对验证环境的 `cjmnet`。所需的历史检测模型适配器和官方评测代码由 `SOURCE_SHA256.json` 按文件校验。海光运行环境、模型权重及验证数据使用服务器上的既有安装。A6 和 A7 可独立运行。

| 文件 | 用途 |
|---|---|
| `config.json`、`SOURCE_SHA256.json` | 固定的实验阈值、模型及源文件校验值 |
| `dataset_adapter.py`、`observation_states.py` | 核对配对扫描、绿色通道、实际点、进入网络的点和各尺度观测状态 |
| `matched_controls.py` | 构造主掩码及三种子随机和两档普通无点对照 |
| `fusion_interventions.py`、`model_adapter.py` | 在融合层执行三项独立干预，核对缓存重放 |
| `pipeline.py`、`analyze.py` | 先验收机会，再执行干预，生成检测指标、对照和门槛报告 |
| `run_all.sh`、`run.py`、`common.py` | 统一入口、源文件校验、运行状态与帧级恢复 |
| `reference/` | 独立保留与 A7 相同的冻结 B0、原版数据接口、固定真值和检测评分适配器 |
| `tests/test_engineering.py` | 两车三车手算、回退、来源标签、网格、对照及报告测试 |
| `METHOD_DESIGN.md` | 归因范围、历史对照和研究判断规则 |

| 变量 | 用途 |
|---|---|
| `A15_RUNTIME` | 已部署的官方 OpenCOOD 运行目录及海光算子 |
| `A15_GT_AUDIT`、`A15_DATASET` | 固定真值审计及相同内容的配对验证视图 |
| `A15_MODEL_DIR`、`A15_SELECTED`、`A15_CHECKPOINT`、`A15_MODEL_CONFIG` | 冻结 B0 选模记录、第 19 轮权重和官方模型配置 |
| `A15_OUT` | 本版独立输出目录，默认位于 `/data/new_disk/cjm_logs/gspr_fusion_interference_a1a5_v3` |
| `GPU` 或 `ROCR_VISIBLE_DEVICES` | 单张物理卡编号 |
| `MODE`、`RESUME` | 阶段与帧级恢复开关 |

代表性子集按 A7 相同规则取每场景 30 帧，另在每场景一个固定帧上逐尺度比较。用 `run_all.log` 查各阶段进度和退出状态。若进程组被同时强制终止，重启时会报告遗留的运行中状态。运行条件和输入必须与阶段合同一致，才能恢复已有结果。

本版修复普通无点匹配遇到多点 S2 时的点数分桶冲突。匹配率、真实扰动幅度及各尺度覆盖检查仍用于全量筛选。已有旧版作业应在当前源码下运行至结束，再部署新版并使用新版输出目录。

候选框诊断现在记录原版后处理实际使用的框和筛选索引。工程验收包含曾触发逐值比较错误的 `2024_06_28_18_48_16/000218`，Pilot 帧清单沿用原方案。旧版帧回执保留在其输出目录，内含旧的候选诊断数据，适用于原源码合同。

对照时优先回传 `FINAL_REPORT.md`、`AP_COMPARISON.csv`、`RESEARCH_DECISION.json`、启动总日志和对应阶段的完成记录。其余规定报告包括 `FINAL_RESULTS.json`、`OBSERVATION_STATE_AUDIT.json`、`SOURCE_LABEL_AUDIT.json`、`INTERVENTION_COVERAGE.json`、`RANDOM_CONTROL_MATCHING.json`、`ATTENTION_DIAGNOSTICS.json`、`SCALE_DIAGNOSTICS.json`、`FAILURE_STAGE_REPORT.json`、`SCENE_COMPARISON.csv` 和 `FAILURE_CASES.md`。按帧复核可使用 `RESULT_INDEX.json` 与相应帧回执。
