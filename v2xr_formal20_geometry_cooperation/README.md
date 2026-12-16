# Formal20 两批八任务

首批包含 D0_a、G0_a、H0_a、G3_a。第二批固定 D0_b、H0_b、G3_b，第四槽由首批结束时的 D5 验收回执决定。四组共享每轮进样顺序，只有同种子完整轮次的输入摘要对账通过后才提交共同轮次。

- contract.py 与 protocol.json 固定实验矩阵、源码和数据合同。数据目录、标签审查与动态真值配对复用 v2xr_conditional_task_utility 的 preflight.py、baseline.py 和 data.py。
- data.py 只在外层请求播种，用 v2xr_geometry_ambiguity_resolution 的 data.py、sensor_coordinates.py 和 geometry_targets.py 记录原生替补链、采集传感器坐标及几何目标。
- models.py 复用官方 PointPillarIntermediateLRF 和 G 系列的 model.py、geometry_encoder.py、geometry_attention.py、geometry_embedding.py，并用 losses.py 保持原有几何损失。正式训练从新的随机初始化开始。
- training.py 保存完整轮次状态，执行 Adam 学习率日程、指定权重保留、健康评估和固定第 20 轮主评估。
- preflight.py 执行六项真实阻断验收，test_core.py 提供低成本静态数据结构与评分用例。
- evaluation.py 与 metrics.py 复用原生匹配和 NMS，独立核对帧序全点平均精度，再用同一次匹配记录计算全局分数排序结果。
- devices.py、launcher.py、run_formal20.sh 负责设备身份、占用记录、两个批次、同轮对账和总日志。
- d5.py 复用原 G/H 几何损失归约函数与掩码口径，保存第二批候选的七项验收。
- report.py、audit.py、interventions.py、mechanism.py、bc.py 负责第 20 轮配对汇总、场景替换、双路反事实及无真值置换。
- seal_source.py、SOURCE_SHA256.json 和部署源码包封存实际依赖。部署包解到独立目录，训练入口按源码摘要校验，服务器无需 Git。

共同轮次的提交凭证位于各批的 epochs 目录。latest_state.pth 只从获得共同凭证的待提交状态提升。中途停止后用同一输出目录继续，恢复到最后一个完整共同轮次。待完成轮次的步数不会累加到已完成更新数。每项子进程同时写入独立日志和总日志。

单卡预检会生成 preflight/READY.json 与逐条证据。READY 需要六项真实服务器检查及固定评测回放通过。主流程在重新核对目标卡的设备身份后启动，物理卡与进程内逻辑卡的映射另有落盘。第 20 轮独立审计和 D5 验收有各自入口，不作为首批开跑条件。

CPU 协议与学习率空跑由独立进程执行，并在读取显卡使用情况前结束。共同轮次提交只检查当前批次的训练进程是否退出。

显卡清单支持海光的 `Card Series` 和 MiB 显存字段，同时兼容旧版的字节字段。已用显存统一换算为字节。若两种单位同时存在，记录较大的读数。显存非零、卡上已有进程及占用查询失败都只写入日志和设备报告，预检和训练按实际执行结果判定。

进程记录支持海光按 PID 分块的输出和原有表格。分块中的 PCI 地址按当次设备清单核对，归属无法确认时将进程字段标为未知，并保留原始查询报错。若块中的 PID 是程序本次启动并已等待退出的查询进程，且明确无设备映射与显存占用，则从监测结果中排除。旧版单 PID 参数被海光工具拒绝时，使用海光的 `--showpidhcus`。
