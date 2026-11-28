# D4-3～D4-6 上传与运行

本包在重装后的海光上执行，仅使用已恢复环境，不安装依赖。四个实验使用同一份F0和缓存，没有D4-1筛选门槛。GPU 3采集共享推理，GPU 0与4按帧索引奇偶分担D4-5。三个进程分卡运行，统计在CPU执行。失败会停止其他通道并保留已提交缓存。

## 恢复记录依据

已读取指定对话“恢复海光服务器科研环境”（01a211a1-2f66-7330-afc4-428afe08f153）的恢复与迁移记录。记录确认PyTorch 2.5.1海光版、Python3.10环境和两个原生扩展导入成功，DTK通过 /opt/dtk-25.04.2/env.sh 设置动态库。V2X-R四个数据目录的物理位置迁到 /data/new_disk/cjm/datasets/，旧 /data/cjm/datasets/ 下保留兼容符号链接。官方运行源码与实验权重/日志仍使用原数据盘记录。当前服务器文件尚未由本轮实测。

依赖采用support_snapshot只读快照，置于新包内部。快照来自已阅读的旧D4、F0、GSPR+A1、C1和冻结评测函数。不会覆盖主项目中同名文件。MANIFEST.json记录来源与哈希。官方OpenCOOD运行代码、数据和权重继续读取服务器既有副本。旧D2中间缓存缺失时会回退到经哈希核对的F0最终预测归档，并记录原生输入只能在本轮逐帧核验的差异；已存在但校验失败的缓存会报错。本包不包含大型点云、权重或编译扩展。

## 上传并解压

在本机用已经连上海光的 SFTP 文件面板，把新版压缩包拖进服务器上的 /home/cjm/。随后在海光终端执行：

```sh
(
  set -e
  cd /home/cjm/OpenCOOD-main/cjmnet
  pkg=/home/cjm/v2xr_radar_geometric_complement_20261127_r6.zip
  test -r "$pkg" || { echo "压缩包还未上传到 $pkg" >&2; exit 1; }
  /home/cjm/miniconda3/envs/opencood/bin/python -m zipfile -t "$pkg"
  /home/cjm/miniconda3/envs/opencood/bin/python -m zipfile -e "$pkg" .
  D4G_OUT=/data/cjm/datasets/logs/v2xr-radar-geometric-complement-v1-r6 \
    sh v2xr_radar_geometric_complement/run_all.sh smoke --background
)
```

压缩包顶层是 v2xr_radar_geometric_complement。若已有任务在使用同名目录，先确认该任务的状态再更新源码。压缩包 SHA256 见随包交付的 SHA256SUMS_r6。

启动器先尝试新盘日志目录，遇到无写权限会尝试旧盘的 /data/cjm/datasets/logs/。两处都不可写时会在启动进程前报错。启动后终端会打印实际日志路径。用 tail -F 和该路径查看进度。冒烟末尾应有 GEOMETRIC_SMOKE_PASS 与 PREFLIGHT.json。真实冒烟和服务器单元测试由海光上的 smoke 执行。

## 确认后运行四项正式诊断

冒烟通过后，以冒烟打印的日志所在目录作为 out。下面以旧盘路径为例：

```sh
cd /home/cjm/OpenCOOD-main/cjmnet
out=/data/cjm/datasets/logs/v2xr-radar-geometric-complement-v1-r6
D4G_OUT="$out" sh v2xr_radar_geometric_complement/run_all.sh full --background
```

full入口自动验收，复用已经有效的smoke缓存，然后采集四项诊断的共享输入与局部反事实。即使D4-3负向也继续D4-4～D4-6。D4-5针对每个合法目标与三个空间尺度最多需要七次前向，成本可能显著超过普通829帧推理。可以中断后用同一命令恢复，只补缺失/未提交项。预检会记录每张卡的可用显存和总显存。显存不足时，日志保留 PyTorch 的实际分配错误。

查看三卡日志：

```sh
tail -F "$out/full.log" "$out/logs/full-shared.log" "$out/logs/full-local0.log" "$out/logs/full-local1.log"
```

## 路径覆盖

入口自动选择恢复记录中的HIP解释器，再检查实际torch.version.hip；不以主机名或Git状态为运行前提。DTK脚本由Bash加载，外层所有Shell语法为POSIX sh。支持以下环境变量，只在现场实际路径不同且已经核对后设置。

| 变量 | 内容 |
|---|---|
| D4G_PYTHON | 已恢复且能导入HIP PyTorch的解释器 |
| D4G_DTK_ENV | DTK环境脚本 |
| D4G_RUNTIME | 含官方opencood包的运行目录 |
| D4G_F0 | F0第20轮结果目录 |
| D4G_REFERENCE | 旧Radar/GSPR补充审计的完整归档目录 |
| D4G_VALIDATE | 原配置validate_dir失效时使用的实际同一数据视图 |
| D4G_OLD_CACHE | 可选旧D4完成缓存 |
| D4G_OUT | 独立服务器输出目录 |

只读旧数据路径依靠迁移中保留的符号链接。入口不会重建链接、修改旧配置文件、重编译或安装软件。缺少文件或身份对不上时在FAILURE日志中给出具体路径。

## 结果

正式完成后生成 D4_3_RESULTS.json、D4_4_RESULTS.json、D4_5_RESULTS.json、D4_6_RESULTS.json、TARGET_DIAGNOSTICS.jsonl.gz、LOCAL_PAIR_DIAGNOSTICS.jsonl.gz、FINAL_REPORT.md、AI_CONTEXT_APPEND.md和COMPLETE.json。PREFLIGHT.json只在本轮真实验收成功后生成。独立逐帧、逐目标缓存保存在shared、canonical、local和cache目录，均有哈希。冒烟结果在smoke_reports中，不能充当正式结果。

重要解释边界见DESIGN.md。B2/B3使用GT和Clean选点，属于离线理想实验。为保持背景一致，B0保留第二来源目标外背景；整车新增的总体效应另由single/double对照报告。固定候选协议使用单来源干预前最终候选，不提升分数阈值来扩候选池，未覆盖的目标单列。
