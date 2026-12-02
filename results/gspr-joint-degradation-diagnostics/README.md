# 第一阶段 P0–P3 天气退化机制诊断结果

2026 年 12 月 2 日，海光完成 P0 的 A7 报告复核和 P1、P2 的 V2X-R 验证。P1、P2 使用相同的 180 个配对验证帧。仅恢复目标区域的检测平均精度（AP70）在雾、雪中分别提高 22.394 和 25.631 个百分点。P3 在 SCOR-W-Fog 执行时中止，尚无可归档的完成报告。

| 文件 | 内容 |
|---|---|
| [阶段综合报告](STAGE1_INTEGRATED_REPORT.md) | P0–P3 的完成状态、逐层线索和两种天气的对照判定 |
| [P2 报告](p2/pilot/FINAL_REPORT.md) | 雾、雪中的目标恢复、背景恢复及两者的交互 |
| [P2 因素对照](p2/pilot/P2_TARGET_BACKGROUND_FACTORIAL.json) | 逐场景差值、重采样区间、净检出、误检和预算判定 |
| [任务状态](STATUS_pilot.json) | 由终端依次打印的四条状态记录合并成数组，时间戳保留 UTC |

归档依据为用户贴回的服务器输出。P0、P1 各自的独立报告及逐帧回执保存在服务器。运行根目录为 `/home/cjm/cjm_logs/gspr_joint_degradation_diagnostics/`。实验设置见 [源码与方法说明](../../gspr_joint_degradation_diagnostics/)。
