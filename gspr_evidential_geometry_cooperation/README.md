# D1–D4 几何机制诊断与 T0–T3 匹配训练

四卡顺序为 D1、D2、D3、D4，随后为 T0、T1、T2、T3。D1 的 V2X-R 和 SCOR-W-Fog 在同一卡上分开进程运行，以隔离两套官方代码。冻结对照先执行小样本工程验收。D2–D4 正式运行先执行固定 30 帧的逐层诊断，再补齐剩余帧。训练各组三轮，训练组合预先固定。下游只依赖相应工程验收。

| 项目 | 说明 |
|---|---|
| `PYTHON` | 已验收的 OpenCOOD 海光 Python 环境 |
| `GEC_P4_ROOT` | 实际完成的 P4 输出根目录，下面应有 `pilot/p4b_S1/`、`pilot/p4c_S1/`、`pilot/pair/`、`pilot/source/` |
| `GEC_P3_PILOT` | 已封存的 SCOR-W-Fog P3 Pilot，默认用户日志目录中的 `gspr_joint_degradation_diagnostics/scorw/pilot` |
| `GEC_A6_MODEL_DIR`、`GEC_A6_CHECKPOINT`、`GEC_A6_MODEL_CONFIG` | 历史 SCOR-W 权重路径移动后使用。字节仍由 P3 合同校验 |
| `GEC_OUT` | 本轮独立输出根目录 |
| `GPU_LIST` | 物理卡号列表。四张卡按列表顺序分配 |
| `MODE` | `preflight`、`smoke`、`diagnostics`、`train`、`report`、`all` |
| `TASK` | 可选 D1–D4 或 T0–T3。单组训练会先验收依赖的诊断路径 |
| `RESUME` | `1` 时按原源码、权重与输入合同复用已完成帧或上一完整轮 |

`run_all.log` 是总日志，`SCHEDULER_STATUS.json` 记录子任务退出码。训练结果位于 `pilot/T*/training`，固定验证位于 `pilot/T*/detection`，诊断位于 `pilot/D*/`。综合报告位于输出根目录。TP、FP、FN 分别是检出、误检和漏检计数。

代码清单和其余冻结依赖列于 `SOURCE_SHA256.json`。模块适配器只加载到本轮当前进程。报告读取 P3/P4 的封存合同及产物，历史运行目录是独立输入。官方运行环境、数据、权重和历史回执仍由服务器提供。
