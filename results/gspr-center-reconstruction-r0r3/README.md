# R0–R3 匹配训练结果

2026-12-06 在海光服务器完成四组各六轮训练及完整验证。研究结论、配置和证据边界见 [AI_CONTEXT.md](../../AI_CONTEXT.md#85-r0r3-中心投票幅度与位移转换匹配训练2026-12-06六轮训练及全量验证完成)。

- [完整验证集第 6 轮](FULL_VAL_AP_COMPARISON_EPOCH6.csv)、[第 3 轮 180 帧](PILOT_AP_COMPARISON_EPOCH3.csv)和[第 6 轮 180 帧](PILOT_AP_COMPARISON_EPOCH6.csv)保留服务器输出值。三张表各有 126 行。
- [配对比较](R0_R3_CONTRAST_REPORT.json)、[目标分层](TARGET_STRATIFIED_COMPARISON.csv)、[模块开关](MODULE_SWITCH_DIAGNOSTICS.json)、[教师监督](TEACHER_SUPERVISION_REPORT.json)与其他机制统计均为原件。
- [服务器报告索引](REPORT_INDEX.json)列出合并报告的校验值。[归档核验清单](ARCHIVE_VERIFICATION.json)记录原始压缩包、回执核验范围及本目录保留的原件。
- 各阶段的合同、报告和逐帧索引保留原目录结构。逐帧检测和逐批样本原件位于本地回传包 `HG/r0r3_results.tar.gz`。模型权重和恢复用状态位于服务器原实验目录。
