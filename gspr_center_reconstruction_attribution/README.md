# D-R2、R4、R5、R6 中心投票收益归因

本目录复用已封存的 M0–M3、C1–C4、R0–R3 源码与 V2X-R 权重、数据和配置。预检验证文件内容和历史回执。默认结果写到独立的 `$HOME/cjm_logs/gspr_center_reconstruction_attribution`。实验使用既有 OpenCOOD 和海光环境。项目部署和实验运行不依赖 Git。

D-R2 只在冻结的历史 R2 权重上做诊断。R4 保留前景和偏移辅助监督。R5 加入晴天教师对原始主干的监督。R6 保留原 R2 单车前向并扩大训练期缺失监督格。四组分别使用一张指定的卡。单组失败会记录原始异常和 traceback，健康组继续。

- [方法设计](METHOD_DESIGN.md)
- [验收、评测与证据](EXPERIMENT_PROTOCOL.md)
