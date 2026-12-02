# 第二阶段 GSPR 受控监督与跨数据集复验

- P4a 在三份冻结权重上运行相同的天气输入干预。P4b 固定训练数据和初始化，对比有无逐点监督。P4c 在固定验证帧上复验两份监督对照的模型。
- `p5_prepare` 只核查跨数据集输入、标签和配对能力。P6 比较已有方法及本项目的证据。P0–P3 属于独立运行目录。
- 总日志在 `S2_OUT/run_all.log`。每个模式分别保存 `smoke/` 或 `pilot/`，子任务日志状态在其 `jobs/` 内。综合报告位于相同的模式目录。

| 变量 | 用途 |
|---|---|
| `S2_OUT` | 独立输出根目录，默认用户家目录下的 `cjm_logs/gspr_stage2_supervision_validation` |
| `PYTHON` | 海光服务器已经验收的 OpenCOOD 环境 |
| `GPU_LIST` / `GPU` | 用户选择的物理卡列表或单卡编号 |
| `S2_TRAIN_ROOT` | 8083 帧 Train 验收目录，内部含 `train/` 和 `manifest.json` |
| `S2_E01_ROOT` | 历史 `E1` 输出根，内含 `T1/D` 和 `T2/D` 的合同、配置和入选权重 |
| `A7_RUNTIME`、`A7_GT_AUDIT`、`A7_DATASET` | P1/P2 使用的官方环境、固定真值审核和配对验证视图 |
| `A7_SELECTED`、`A7_CHECKPOINT`、`A7_MODEL_CONFIG` | 冻结的 B0 入选记录、权重和官方配置 |
| `S2_LAMBDA` | 逐点监督系数，默认 0.1。仅允许依据 Train 检查调整，修改后使用独立输出目录 |
| `S2_TRAIN_SEED`、`S2_TRAIN_EPOCHS` | 显式正式扩展的种子和训练轮数接口，默认 3 轮，统一 `all_ready` 限制为短训练 |
| `S2_REFERENCE_ROOT`、`S2_PHYSICS_ROOT`、`S2_OPV2VW_ROOT` | 已有跨数据集路径 |
| `S2_OPV2VW_VAL_PAIRS` | 已核证的 OPV2V-W Validate 配对清单，格式见 `cross_dataset_adapter/validate_pairs.template.json` |
| `S2_OPV2V_MODEL_DIR` | 供 P5 核验的历史 OPV2V 逐点监督 GSPR 权重目录 |

调度先启动与 P3 无关的 CPU 任务。预检通过后同时分派三份历史权重复验和 Train 标签验收。标签验收通过后，S0/S1 取得首批可用卡。两组逐轮训练输入校验一致后，P4c 复验可分别占卡。单卡时，涉及 GPU 的任务按可用顺序执行。训练 `F0–F3` 由用户显式指定，统一入口不会自动启动这些可选组。

历史 T1 归档缺失或当前账号无权读取时，S0/S1 共同使用通过校验的 B0 初始化，训练仍按 T1 天气配方。P4a 报告跳过无法读取的历史权重及原因。可读归档的身份或哈希错误仍会阻止对应对照。

源码和依赖按 `SOURCE_SHA256.json` 核验。模型、数据和历史报告使用现有服务器资产。轮末为训练恢复点，未提交的一轮从此前完整状态重放。四卡调度恢复时可以为任务分配相同型号和架构的另一张卡，每轮记录实际物理卡。冻结复验按同一输入和检查点的已提交帧恢复。烟测和正式验证分别保存。
