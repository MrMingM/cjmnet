# 第一阶段 P0–P3 天气退化机制诊断结果

2026 年 12 月 2 日，海光完成 P0 的 A7 报告复核和 P1、P2 的 V2X-R 验证。P1、P2 使用相同的 180 个配对验证帧。仅恢复目标区域的检测平均精度（AP70）在雾、雪中分别提高 22.394 和 25.631 个百分点。P3 修复后完成 SCOR-W-Fog 的 270 帧试跑，补回目标几何比去噪基线提高 15.818 个百分点，自动研究判定未通过稳定几何信号门槛。

| 文件 | 内容 |
|---|---|
| [阶段综合报告](STAGE1_INTEGRATED_REPORT.md) | P0–P3 的完成状态、逐层线索和两种天气的对照判定 |
| [P2 报告](p2/pilot/FINAL_REPORT.md) | 雾、雪中的目标恢复、背景恢复及两者的交互 |
| [P2 因素对照](p2/pilot/P2_TARGET_BACKGROUND_FACTORIAL.json) | 逐场景差值、重采样区间、净检出、误检和预算判定 |
| [P3 试跑报告](scorw/pilot/FINAL_REPORT.md) | 目标与背景几何、强度、交互及强度对照结果 |
| [P3 研究判定](scorw/pilot/RESEARCH_DECISION.json) | 光学匹配、几何信号与研究取舍 |
| [首轮任务状态](STATUS_pilot.json) | 四条任务状态快照，含首轮中止的 P3，时间戳保留 UTC |

归档依据为用户贴回的服务器输出。P0、P1 各自的独立报告及逐帧回执保存在服务器。P3 复跑确认于北京时间 16:01:53 正常完成，已回传两份报告，其他明细仍在服务器。运行根目录为 `/home/cjm/cjm_logs/gspr_joint_degradation_diagnostics/`。实验设置见 [源码与方法说明](../../gspr_joint_degradation_diagnostics/)。
