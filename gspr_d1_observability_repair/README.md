# V2X-R D1 独立修复与空间退化对照

本目录复用服务器上已安装的冻结 V2X-R 官方运行环境、P4b/P4c 和旧 D1 回执。历史源码及数据是只读依赖。只需部署本目录。源码哈希、历史权重、逐帧输入和固定真值校验均在独立输出目录记录。

| 环境变量 | 含义 |
|---|---|
| `PYTHON` | 原实验的海光 OpenCOOD 环境 |
| `D1R_OLD_ROOT` | 旧 D1 所在的 GEC 根目录，默认家目录下的 `cjm_logs/gspr_evidential_geometry_cooperation_v2` |
| `D1R_P4_ROOT` | 默认从旧 GEC 的预检回执读取。只有历史结果移动后才需要指定 |
| `D1R_OUT` | 本轮独立输出根目录，默认家目录下的 `cjm_logs/gspr_d1_observability_repair` |
| `MODE` | `preflight` 审计旧回执并核验数据、`smoke` 核验少量帧、`pilot` 或 `all` 运行完整 180 帧、`report` 重汇总完整已封存回执 |
| `RESUME` | `1` 保留同一运行合同下已封存的帧 |

旧版审计与总日志位于输出根目录。烟测和完整诊断分别位于 `smoke/` 与 `pilot/`。重新生成的汇总报告位于 `report/`。物理卡 4 在每次启动推理进程前检查进程归属、利用率和显存，初始化后复核实际 PCI 地址。实验固定为冻结推理。
