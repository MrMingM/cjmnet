# 第一阶段 P0–P3

本包部署在已包含 A6、A7、A1–A5 的 `cjmnet`。使用这些已经归档的算法和官方运行环境，按源码 SHA-256 校验，无需 Git 元数据。所有真实数据推理都在海光执行。

| 文件 | 用途 |
|---|---|
| `run_all.sh`、`run.py` | 统一入口、启动日志、合同和逐帧恢复 |
| `config.json`、`SOURCE_SHA256.json` | 固定探针数量、筛选、对照容差与源码清单 |
| `common.py`、`scoring.py`、`integrated.py` | 独立输出、同帧指标、场景统计，以及综合报告 |
| `p0_report_audit.py` | 核验既有 A7 Pilot 及其六帧探针，无模型加载 |
| `v2xr_joint/` | A7 数据接口、标签验收、P1/P2 干预、边界误检和逐层探针 |
| `scorw_geometry/` | 完整来源核验、几何与强度因素对照、光学校准和冻结可靠性 |
| `tests/`、`METHOD_DESIGN.md` | 合成验收及归因口径 |

| 变量 | 用途 |
|---|---|
| `P03_OUT` | 公用总日志和独立任务输出的根目录。默认 `/data/new_disk/cjm_logs/gspr_joint_degradation_diagnostics` |
| `P0_A7_PILOT` | 已完成的 A7 Pilot 报告目录，默认指向 `gspr_context_propagation_a7_tracefix/pilot` |
| `A7_RUNTIME`、`A7_GT_AUDIT`、`A7_DATASET` | 复用 A7 的官方运行环境、固定真值审计和配对验证视图 |
| `A7_MODEL_DIR`、`A7_SELECTED`、`A7_CHECKPOINT`、`A7_MODEL_CONFIG` | 复用 A7 冻结的纯激光雷达 B0 第 19 轮及配套配置 |
| `P3_A6_ROOT` | A6 输出根。默认 `/home/cjm/cjm_logs/gspr_physical_degradation_a6_v2`，用于原探针审计和输入路径回读 |
| `P3_SCORW_DATASET`、`P3_SCORW_CLEAN` | SCOR-W-Fog 数据及原始晴天视图。可沿用 A6 预检记录或原 A6 环境变量 |
| `P3_MODEL_DIR`、`P3_CHECKPOINT`、`P3_MODEL_CONFIG` | 监督天气 GSPR 的 A6 权重位置。可回读 A6 预检或沿用其环境配置 |
| `TASK`、`MODE`、`RESUME` | 任务、阶段、断点恢复开关 |
| `ROCR_VISIBLE_DEVICES` 或 `GPU` | 推理任务所用的单张物理卡。P0 与汇总只使用 CPU |

P0 使用 CPU。并行入口为 `p0`、`p1`、`p2` 和 `scorw`，后三个任务各使用一张指定物理卡。P1 和 P2 使用相同型号的卡及同一个输出根目录。P1 保存每帧的 Clean、V0 和 V2，P2 在自己的卡上运行 V4 和 V5 并复用这些基线。如果该帧基线尚未写完，P2 会在总日志记录等待。`v2xr` 仍可作为 P1 和 P2 的单进程合并入口。

总日志位于 `P03_OUT/run_all.log`。每个任务有独立锁和状态文件。Pilot 会先通过 Smoke。邻车专门扩展模式为 `peer`，需要已有同合同的 P1 Pilot 或合并模式 Pilot 达到预设门槛。

回传根目录的 `STAGE1_INTEGRATED_REPORT.md`、`run_all.log`、`STATUS_*.json`，以及 `p0/`、`v2xr/p1/pilot/`、`v2xr/p2/pilot/`、`scorw/pilot/` 下的 Markdown、JSON、CSV 报告与 `CONTRACT.json`、`COMPLETE.json`、`RESULT_INDEX.json`。合并模式的结果位于 `v2xr/pilot/`。逐帧回执和 Smoke 报告可在需复核时补取。综合报告会注明尚未完成的任务。
