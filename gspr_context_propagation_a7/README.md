# A7 天气上下文干扰传播

本包供已有 V2X-R 官方评测环境的 `cjmnet` 使用。包内只有 A7 源码、配置和合成测试。需要仓库里的原权重适配器、官方评测和历史审计接口，以及海光上已经编译好的官方运行环境。A6 的输出和运行状态不参与 A7。

## 输入和输出设置

| 变量 | 内容 |
|---|---|
| `A7_RUNTIME` | 已安装原版 OpenCOOD 和兼容海光的算子的目录。 |
| `A7_GT_AUDIT` | 历史 `v2xr-official-gt-audit-v1`。包含 `input_manifest.json`、`contract.json`、`protocol.json` 和 `per_frame.jsonl`。 |
| `A7_DATASET` | 官方配对验证视图，默认取审计目录下的 `data_view/validate`。可指向迁移后相同内容的视图。 |
| `A7_MODEL_DIR` | 原训练选模目录 `gspr-repe-rocm-20261025-v4/B0`。 |
| `A7_SELECTED` | 可覆盖原选模记录的位置。 |
| `A7_CHECKPOINT` | 可覆盖第 19 轮权重的位置。 |
| `A7_MODEL_CONFIG` | 历史官方评测使用的纯激光雷达配置文件。 |
| `A7_OUT` | A7 专用结果目录，默认在数据盘的 `cjm_logs/gspr_context_propagation_a7`。 |
| `GPU` 或 `ROCR_VISIBLE_DEVICES` | 本次物理卡编号。进程只看见这一张卡。 |

预检核验模型、官方加载器、固定晴天真值及真实配对帧。工程验收还核对重复推理、原模型旁路、晴天同条件替换和单车邻车干预恒等性。子集阶段先完成或核验工程验收，再按固定帧清单跑两种天气。全量阶段读取同一合同下已完成的子集筛选，按天气启动通过门槛的条件。

运行状态、失败和完成信息统一写在 `run_all.log`，各阶段的状态另写 `STATUS_*.json`。每个配对帧完成后，提交分组结果和含校验值的帧回执。恢复时验证已提交文件，再补跑未提交的帧。若整个进程组被强行结束，下一次启动同一阶段会报告上次遗留的运行中状态。

## 回传文件

回传所运行阶段的 `FINAL_REPORT.md`、`FINAL_RESULTS.json`、`AP_COMPARISON.csv`、`SCENE_COMPARISON.csv`、`FAILURE_CASES.md` 和 `RESEARCH_DECISION.json`。

一并回传 `TARGET_PROTECTION_AUDIT.json`、`BACKGROUND_INTERVENTION_AUDIT.json`、`RANDOM_CONTROL_MATCHING.json`、`FEATURE_PROPAGATION_REPORT.json`、`LAYER_ATTRIBUTION_REPORT.json`、`SPATIAL_DISTANCE_REPORT.json` 和 `FAILURE_STAGE_REPORT.json`。

工程证据包括根目录 `run_all.log`、`STATUS_*.json`、`PREFLIGHT_*.json`，以及对应阶段的 `CONTRACT.json`、`COMPLETE.json`、`RESULT_INDEX.json` 和 `smoke/SMOKE_REPORT.json`。需复核具体目标时，补回 `frames/` 以及各天气、各条件的逐帧结果目录。

本地检查只覆盖合成软件数据与静态源码。真实数据、海光推理及科研结果等待服务器验收。
