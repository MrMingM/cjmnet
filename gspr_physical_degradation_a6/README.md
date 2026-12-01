# GSPR A6 天气物理退化诊断

此目录在冻结的 GSPR＋PointPillars＋AttFuse 上运行 SCOR-W-Fog 的配对推理。A0 将重新计算。局部恢复强度、删除天气点、联合干预和物理校正都从原始输入点云开始。实验设计见 [METHOD_DESIGN.md](METHOD_DESIGN.md)。

## 解压和配置

ZIP 只含 A6 目录。解到已有的 `cjmnet` 根目录，其中应有现成的 `opencood`、`attfuse_gspr`、`scorw_dataset` 等源码和可以运行历史点柱模型的海光 Python 环境。`SOURCE_SHA256.json` 核验 A6 文件及所调用的仓库源码。服务器不需要 Git 元数据。

```sh
cd /home/cjm/OpenCOOD-main/cjmnet
unzip -n /path/to/gspr_physical_degradation_a6.zip

export PYTHON=/home/cjm/miniconda3/envs/opencood/bin/python
export A6_DATASET=/actual/path/scorw-fog-v1-coveragefix
export A6_MODEL_DIR=/actual/path/gspr_joint_full_v1_seed20260907_20260907_161155
export A6_OUT=/data/new_disk/cjm_logs/gspr_physical_degradation_a6_v2
```

已解压第 1 版时，可用 `unzip -o` 更新包内的 A6 源码。第 2 版固定 A6d 上限为 25，C1 根据同一训练子集重新校准。第 2 版使用新的运行合同和输出目录。先以 `RESUME=0` 启动第 2 版，后续在第 2 版目录里恢复。

| 配置 | 含义 |
|---|---|
| `A6_DATASET` | 数据根目录。包含 `clean`、`fog`、`records` 和 `manifests`。需要已有 `TRAIN_SELECTION.json` 和 `VALIDATE_SELECTION.json`，以及相应的生成回执和 `provenance.npz`。 |
| `A6_CLEAN_ROOT` | 可选。晴天链接迁移失效时指向有 `train/` 和 `validate/` 的原始晴天根目录。点云和元数据仍须匹配历史哈希。 |
| `A6_MODEL_DIR` | 包含原联合训练的 `net_best_validation.pth` 和 `config.yaml`。两者迁移后可分别通过 `A6_CHECKPOINT`、`A6_MODEL_CONFIG` 指定文件。 |
| `A6_OUT` | A6 独立输出根目录。建议使用数据盘。 |
| `GPU` | 本次使用的物理卡编号。也可直接设置单张 `ROCR_VISIBLE_DEVICES`。程序内的 `cuda:0` 指这张可见的海光卡。卡上有其他任务时，脚本继续运行。 |

历史数据路径为 `/data/cjm/datasets/scorw-fog-v1-coveragefix`。本轮不依赖这个路径实际存在。历史权重 SHA-256 为 `93598c7f6cde8c8caa54155cde98bbe75ff2921481b24928a2172e2d6c5dd4c1`。预检会记录实际模型配置哈希。数据源和权重使用只读路径。

## 启动和恢复

下例使用物理卡 3。运行时将 `3` 换成所选卡号。

```sh
GPU=3 MODE=preflight sh gspr_physical_degradation_a6/run_all.sh
GPU=3 MODE=smoke sh gspr_physical_degradation_a6/run_all.sh

mkdir -p "$A6_OUT"
nohup env GPU=3 MODE=pilot RESUME=0 sh gspr_physical_degradation_a6/run_all.sh \
  >> "$A6_OUT/launcher.log" 2>&1 </dev/null &
echo "$!" > "$A6_OUT/pilot.pid"
tail -f "$A6_OUT/run_all.log"
```

`preflight` 检查源码、原权重、读取环境和数据回执，并运行合成单元测试。`smoke` 在真实协作帧上做工程验收。`pilot` 会先完成或按同一合同复核 Smoke，再逐帧运行 A0、Clean、A6a–A6d 和 C1/C2。各条件从同一批读取的数据开始，分目录提交结果。只有当 `pilot/RESEARCH_DECISION.json` 允许复验时，才可单独启动 `MODE=full`。

```sh
# 主动中断时，向本次后台启动器发送 TERM 信号
kill -TERM "$(cat "$A6_OUT/pilot.pid")"

# 已确认旧进程退出后，仍使用相同路径和运行设置恢复
nohup env GPU=3 MODE=pilot RESUME=1 sh gspr_physical_degradation_a6/run_all.sh \
  >> "$A6_OUT/launcher.log" 2>&1 </dev/null &
echo "$!" > "$A6_OUT/pilot.pid"

# Pilot 通过筛选时，单独启动全量开发复验
nohup env GPU=3 MODE=full RESUME=0 sh gspr_physical_degradation_a6/run_all.sh \
  >> "$A6_OUT/launcher.log" 2>&1 </dev/null &
echo "$!" > "$A6_OUT/full.pid"
```

恢复其他阶段时，沿用该阶段的 `MODE` 并设置 `RESUME=1`。已提交的逐帧结果会按输入、源码、模型、运行环境和结果哈希复核。中途未提交的帧会补跑。检测到已提交文件变化时会停止并给出文件位置。日志会打印正在运行的条件和帧，以及异常退出状态。若启动器和工作进程一起被强行结束，下一次同阶段启动会根据留存的 `RUNNING` 状态记录上次异常退出。

## 回传结果

请回传 `pilot/` 或 `full/` 内以下报告，以及同目录的 `CONTRACT.json`、`COMPLETION.json`、`RESULT_INDEX.json`。

| 文件 | 内容 |
|---|---|
| `FINAL_REPORT.md` | 七个机制问题的结论与适用范围。 |
| `FINAL_RESULTS.json` | 全局及历史平均精度、检出计数、恢复及损失、误检变化、分层结果、框误差、时间及场景区间。 |
| `AP_COMPARISON.csv` | 各组 AP30、AP50、AP70，含历史按帧排序值。 |
| `SCENE_COMPARISON.csv` | 各场景 AP70、配对差值与检出变化。 |
| `POINT_FLOW_REPORT.json` | 天气点有效槽位、C2 匹配和缺额，以及删除后补位。 |
| `INTENSITY_CORRECTION_REPORT.json` | C1 的训练集校准。按源车距离和光学厚度报告 A6d 封顶、强度饱和、与晴天的误差，以及裁剪后 A6d 与 C1 的输入差。 |
| `FEATURE_DIAGNOSTICS.json` | 逐层差异、漏检前后的分数和固定可靠性对照。 |
| `FAILURE_CASES.md` | 配对目标案例及误检例。 |
| `RESEARCH_DECISION.json` | 本轮输入干预的复验筛选、可进入全量的条件组合，以及 A6d 与 C1 的有效输入差异。面向点云稀疏化的编码仍待专门实验。 |

一并回传根目录的 `run_all.log`、对应 `STATUS_*.json`、`PREFLIGHT_*.json` 与 `smoke/SMOKE_REPORT.json`。复核逐帧检测时，另外回传该阶段的 `frames/` 和各条件子目录的 `frames/`，并附各条件的 `FAILURE_CASES.json`。逐帧结果包含固定真值、检测框、分数、匹配和槽位身份哈希。

## 本地检查

在现有仓库根目录运行下列命令，可使用 NumPy 执行合成单元测试和 shell 语法检查。

```sh
python -B -m unittest discover -v -s gspr_physical_degradation_a6/tests
sh -n gspr_physical_degradation_a6/run_all.sh
```

真实数据读取、历史权重加载、海光推理及科研结果需由服务器运行确认。
