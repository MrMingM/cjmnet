# HGR 第一阶段部署与恢复

本目录提供冻结 A1 的三项机制诊断。三种天气共用一份缓存，D1、D2、D3 在缓存验收后并行使用 CPU。完整源码包 `hgr_stage1_source_v3.zip` 同时提供诊断源码、原 A1 依赖和评测清单，可从恢复后的部分项目独立部署。官方运行目录、数据和正式权重仍从服务器指定路径读取。

## 部署

在海光项目仅恢复部分目录时，把完整源码包拖到 `/home/cjm/`，在海光执行：

```sh
export HGR_SOURCE=/home/cjm/hgr-stage1-source-v3
unzip -n /home/cjm/hgr_stage1_source_v3.zip -d /home/cjm &&
cd "$HGR_SOURCE" &&
sha256sum -c SHA256SUMS
```

后续启动命令从 `/home/cjm/hgr-stage1-source-v3` 执行。只包含 `hgr_diagnostics/` 的增量包适用于具有原 A1 和官方审计源码的完整项目。

### 完整项目的增量部署

从 Windows 将压缩包上传到海光的 `/home/cjm/hgr_diagnostics_stage1.zip`。若使用 SSH，先根据项目的 `HAIGUANG_SSH.md` 通过可信渠道核验重装后的主机指纹，然后在 Windows PowerShell 执行以下命令。也可以用已有的文件传输方式上传到同一位置。

```powershell
scp "D:\Colla_perception\mymodule\cjmnet\hgr_diagnostics_stage1.zip" cjm-admin1:/home/cjm/hgr_diagnostics_stage1.zip
```

在海光终端确认上传成功，再解压到恢复后的项目根目录。

```sh
export HGR_SOURCE=/home/cjm/OpenCOOD-main/cjmnet
cd "$HGR_SOURCE" &&
ls -lh /home/cjm/hgr_diagnostics_stage1.zip &&
unzip -n /home/cjm/hgr_diagnostics_stage1.zip &&
test -r hgr_diagnostics/run_all.sh
rocm-smi --showbus --showuse --showmeminfo vram
rocm-smi --showpids
findmnt -M /data/new_disk -o TARGET,SOURCE,OPTIONS
df -h /data/new_disk /dev/shm
```

默认从历史位置读取输入。路径恢复到其他位置时，导出对应变量。所有路径通过清单和源文件哈希核对。官方评测需要点云、标注以及用于视野裁切的相机资料，也会加载雷达辅助文件。检测模型只使用激光雷达。

| 变量 | 含义与默认路径 |
|---|---|
| `HGR_PYTHON` | `/home/cjm/miniconda3/envs/opencood/bin/python` |
| `HGR_RUNTIME` | `/data/cjm/datasets/v2xr-official-runtime-v1`，包含官方源码及已可导入的原生算子 |
| `HGR_A1_WEIGHT` | `/home/cjm/datasets/logs/gspr-ggca-v3/A1/epochs/20/checkpoint_4b267b6c71aa7a15aacc48d1b73af4f1d380f086acef8b94be887371f832799a.pth` |
| `HGR_A1_CONFIG` | `/data/cjm/datasets/logs/v2xr-official-attfuse-model-v1/config.yaml`，原 A1 正式评测实际引用的配置 |
| `HGR_GT_AUDIT` | `/data/cjm/datasets/logs/v2xr-official-gt-audit-v1`，须有 `input_manifest.json`、`protocol.json`、`contract.json` 和 `per_frame.jsonl` |
| `HGR_D1C` | `/data/cjm/datasets/logs/v2xr-dminus1c-protocol-v1`，提供固定真值 `gt_manifest.json` |
| `HGR_OVERLAY` | 默认使用 `input_manifest.json` 指向的三天气官方验证视图，可指向同文件内容的恢复位置 |
| `HGR_TRAIN` | `/data/new_disk/cjm/datasets/v2xr-official-train-v2`，需包含 `manifest.json` 和 `train/`，只用于距离分箱检查 |
| `HGR_GPU` | 手动指定刚核验为空闲的物理卡号。只有烟测与缓存提取使用 |
| `HGR_GPU_MONITOR` | 默认 `rocm-smi` |
| `HGR_RUN` | 新的独立结果目录。使用数据盘并预留约 75 GiB |

首次启动前需要恢复解释器、官方运行目录和上述输入。启动脚本会重新检查驱动、显卡占用、设备映射、文件内容、历史真值和真实数据。依赖损坏、文件改动或正式源文件哈希不符时查看对应日志。

## 后台运行

下例使用 0 号卡，启动前以刚查看的占用为准。实验目录和启动日志都放到同一个可写父目录下。若 `/data/new_disk/cjm_logs` 由管理员维护，可请管理员为本实验创建由 `cjm` 持有的 `/data/new_disk/cjm_logs/hgr-stage1`，然后将下例的 `HGR_BASE` 改为该目录。示例使用数据盘上 `cjm` 的个人目录。只有挂载和写权限检查通过后才会启动。

```sh
HGR_BASE=/data/new_disk/cjm/hgr-runs
export HGR_RUN="$HGR_BASE/hgr-stage1-v3"
export HGR_GPU=0
if cd "${HGR_SOURCE:-/home/cjm/OpenCOOD-main/cjmnet}" &&
   test -r hgr_diagnostics/run_all.sh &&
   findmnt -M /data/new_disk -o OPTIONS -n | tr ',' '\n' | grep -qx rw &&
   mkdir -p "$HGR_BASE" &&
   test -w "$HGR_BASE"; then
    nohup sh hgr_diagnostics/run_all.sh all >>"$HGR_RUN.launch.log" 2>&1 </dev/null &
    printf 'PID=%s\n日志=%s\n' "$!" "$HGR_RUN.launch.log"
else
    printf '%s\n' '启动已停止。请检查项目解压位置、新盘挂载和输出目录写权限。' >&2
fi
```

如需先单独验收，后台运行同一条命令，把 `all` 改成 `smoke`。烟测覆盖六个验证场景中的前三个场景，每种天气三个真实配对帧，并抽查 32 个训练场景的距离分箱。通过后可对同一输出目录运行 `all`。缓存和分析阶段只依赖 SHA-256 校验。读写速度与运行时间取决于恢复后的磁盘和服务器。

```sh
tail -f "$HGR_RUN.launch.log"
tail -f "$HGR_RUN/CACHE/run.log"
tail -f "$HGR_RUN/D1/run.log" "$HGR_RUN/D2/run.log" "$HGR_RUN/D3/run.log"
```

## 断点恢复

原进程退出后，用相同源码和结果目录启动。部分缓存要求使用同一块物理卡及相同环境。缓存按帧原子提交，恢复会重读官方数据流以保持顺序，只为未提交帧执行模型前向。已完成的统计有逐文件校验。统计失败从已验收缓存独立重跑该分析，D1、D2、D3 的结果互相独立。

```sh
# 缓存未完成时，原环境和原物理卡接续，然后继续三项分析。
nohup sh hgr_diagnostics/run_all.sh all >>"$HGR_RUN.launch.log" 2>&1 </dev/null &

# 缓存已完成时，下面以 D2 失败为例。
nohup sh hgr_diagnostics/run_all.sh D2 >>"$HGR_RUN.D2.resume.log" 2>&1 </dev/null &

# 三项各自完成后补生成最终报告。
nohup sh hgr_diagnostics/run_all.sh report >>"$HGR_RUN.report.log" 2>&1 </dev/null &
```

缓存门禁见 `cache/SMOKE.json` 和 `cache/COMPLETE.json`，逐帧前向差值见 `cache/smoke_equivalence.json`。各分析的 `PROCESS.json` 保存退出码，`FAILURE.json` 保存失败栈，`COMPLETE.json` 绑定本分析结果和缓存身份。共用缓存包含三天气的逐帧文件清单、输入文件与真值身份、权重与配置、环境和源文件哈希。更改源码、配置或数据后，使用新的运行目录。

完成产物为 `D1/D1_REPORT.md`、`D2/D2_REPORT.md`、`D3/D3_REPORT.md`、`FINAL_REPORT.md`、相应 CSV 与 JSON、逐目标记录、案例及 `AI_CONTEXT_APPEND.md`。实验定义见 [METHOD_DESIGN.md](METHOD_DESIGN.md)。
