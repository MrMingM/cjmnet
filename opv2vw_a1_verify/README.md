# OPV2V-w 当前 A1 配对验证

## 实验问题

`AI_CONTEXT.md` 第 7.2 节已经记录早期 OPV2V-w 的三种子 A1 结果。早期接口使用 `opv2v_gspr_a1/aggregation.py`，其中残差强度随原柱特征幅度参与反向传播。当前 V2X-R 的 `gspr_ggca/modules.py` 在这处停止梯度。早期三种子结果与历史 GSPR 的差值也未形成同一次运行的成对因果对照。

本实验复用 V2X-R 正式使用的 `GGCA(level=1)`，以及 OPV2V 原来的逐点 GSPR、柱编码、协作融合和检测头。A1 的近邻与柱体聚合直接使用已登记源码。原版 OPV2V 接口提供点柱归一化后的激活和每辆车的传感器原点。点云由 OPV2V 加载器一次投影到自车坐标，A1 用同一坐标下的原点计算距离。

| 组别 | 配置 | 回答的问题 |
|---|---|---|
| A0 | 同一 OPV2V GSPR-AttFuse 起点继续训练 | 匹配基线 |
| A1 | 同一起点，加零初始化的当前 A1，独立继续训练 | 重训后 A1 有多少增量 |
| A1_off | 取 A1 第五轮权重，推理时旁路 A1 | 已训模型依赖该残差的程度 |

两组共享初始 OPV2V 权重，包括已训练的可靠性前端。两组均微调整个网络，保留相同的 GSPR 正则，训练阶段追加的是目标框监督。没有新增逐点标签或 A1 专用损失。使用已生成的开发天气数据，每轮按约 60% 晴天以及其余三类天气等分，把 6,374 个训练帧各读一次。两组共用训练顺序、天气、逐帧随机状态、批量 2、AdamW 学习率 0.00002、种子 20261017。固定第五轮，验证集和测试集的分数均不影响选轮次。

验收读取开发集四种天气各一个真实帧，验证零初始化时分类、回归、出框和置信度一致，并各执行两次短训练更新。正式只评一次完整晴天验证，再评四个配对测试集，每种 2,170 帧。每帧检查车辆/帧身份和真值；无预测帧以零预测计入。指标沿用 OPV2V 逐帧排序、鸟瞰框重叠比例 0.3、0.5、0.7。主指标为雾雨雪等权 AP70。各天气及关闭支路实验单独报告。按场景内 16 帧成块配对重采样 1,000 次，区间反映单训练种子的测试集波动。开发天气来自固定物理模拟，测试天气来自已有的 OPV2V-w 发布数据。

## 海光部署

将 `opv2vw_a1_verify_offline.zip` 上传到 `/home/cjm/`，解压到新目录。

```sh
src=/home/cjm/opv2vw-a1-verify-source-v1
mkdir "$src" && unzip -t /home/cjm/opv2vw_a1_verify_offline.zip &&
unzip -n /home/cjm/opv2vw_a1_verify_offline.zip -d "$src" && cd "$src"
```

脚本默认使用物理卡 3，启动前校验显卡空闲和逻辑号码对应关系。包内包含 OPV2V 本次实际用到的 Python 源码。环境使用海光已有 ROCm、Open3D、spconv/cumm、Shapely 和 `box_overlaps` 扩展。启动器优先从已安装的 V2X-R 官方运行时寻找扩展，其 `.pyx` 源码哈希与 OPV2V 相同。扩展若安装在其他目录，设置 `OPV_NATIVE_ROOT` 为包含 `opencood/utils/box_overlaps*.so` 与对应 `.pyx` 的运行时根目录。

| 变量 | 默认路径 |
|---|---|
| `OPV_CLEAN` | `/data/scd/datasets/opv2v_official_data_dumping` |
| `OPV_DEV_WEATHER` | `/data/new_disk/opv2v-physics-fixed-v1` |
| `OPV_TEST_WEATHER` | `/data/new_disk/opv2v-w` |
| `OPV_BASE_WEIGHT` | `/data/cjm/datasets/logs/gspr_joint_full_v1_seed20260907_20260907_161155/net_best_validation.pth` |
| `OPV_BASE_CONFIG` | 权重同目录的 `config.yaml` |
| `OPV_PYTHON` | `/home/cjm/miniconda3/envs/opencood/bin/python` |

```sh
cd /home/cjm/opv2vw-a1-verify-source-v1
export OPV_RUN=/data/new_disk/cjm/opv2v-runs/opv2vw-a1-verify-v1
export OPV_GPU=3
mkdir -p "$(dirname "$OPV_RUN")"
rocm-smi --showuse --showmeminfo vram --showpids
nohup sh opv2vw_a1_verify/run_all.sh >>"$OPV_RUN.launch.log" 2>&1 </dev/null &
printf 'PID=%s\n' "$!"
tail -F "$OPV_RUN.launch.log"
```

先单独验收可给脚本加 `smoke` 参数。正式边训练边保存已提交轮次，评测按整个天气提交。中断后保留相同的路径和环境，再运行同一条后台命令。日志放在输出目录旁。实验完成后回传输出目录中的 `FINAL_REPORT.md`、`FINAL_RESULTS.json`、`SMOKE.json`、`CONTRACT.json`、`TEST_CONTRACT.json` 和 `SELECTED.json`。原始逐帧统计保存在 `test/<weather>/frames.jsonl`。
