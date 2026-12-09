# V2X-R 最终结构筛选和官方基线

本目录提供 J2、J3、J4 六轮匹配微调和 J0 二十轮官方裸模型训练。源码包同时携带实验引用的仓库内历史代码。训练数据、已封存的历史权重、历史逐帧回执以及服务器的官方 OpenCOOD/HIP 环境由原有部署提供。

| 阶段 | 输出位置 |
| --- | --- |
| 预检及公共合同 | `preflight/matched`、`preflight/J0`、`FINAL_20E_COMMON_CONTRACT.json` |
| 烟测及正式训练 | `smoke/<组>`、`train/<组>` |
| 逐帧预测和固定目标 | `evaluation/<组>/<范围>/frames`，J0 官方缓存位于相应范围的 `predictions` |
| 总日志和阶段状态 | `run_all.log`、`RUN_STATUS.json`、`logs` |
| 独立结论 | `MODEL_SELECTION_REPORT.md`、`J0_FINAL_REPORT.md` |
| 最终归档 | `FINAL_REPORT.md`、`REPORT_INDEX.json` |

所有运行以 SHA-256 或规范化合同核验版本。部署环境不依赖 Git。结果路径必须与既有源码和历史结果相互独立。运行器支持分阶段检查和恢复，完成的轮次有权重、完整训练状态和原始回执。单个任务故障会保留其他任务的进度，并在总日志输出原始 traceback。

默认历史结果目录与往次实验命名一致。实际目录有版本后缀时通过 `J_M03_ROOT` 与 `J_ATTR_ROOT` 指定。J0 的默认输入清单来自 M03 已封存的历史预检。可以用 `J_J0_INPUTS` 指向带 `train`、`train_audit`、`train_audit_sha256`、可选 `paths` 的等价 JSON，使 J0 在没有 M03 模型档案时独立运行。所有路径指向已有数据和审计，结果程序不会生成替代数据。

调度修复补全了训练进程的实验组参数。恢复时 `TASK=matched` 只调度 J2、J3、J4。可以用 `J_J0_RESULT_ROOT` 指向完成的 J0 原始目录。最终汇总会核对旧报告哈希和固定验证集，再在新结果目录的 `reused_j0` 留存报告副本及来源。修复版使用独立的结果根目录。

[模型设计](METHOD_DESIGN.md) · [实验合同和报告口径](EXPERIMENT_PROTOCOL.md)
