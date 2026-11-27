# V2X-R R1-Fair

R1 在双模态 AttFuse 上接入作者的多模态扩散去噪。先用 Radar 引导 LiDAR 特征去噪，再按作者的非零掩码和 AttFuse 进行检测。运行需要海光现有 `opencood` 环境、V2X-R 官方运行副本、LR0 已完成档案和同一份数据。运行核对文件 SHA256。

## 海光启动与日志

在服务器项目目录执行。新盘目录可写时优先使用新盘，备用目录为 `/data/cjm/datasets/logs/v2xr-mdd-r1-v1`。入口第一行日志会打印实际路径。

```sh
cd /home/cjm/OpenCOOD-main/cjmnet
log=/data/cjm/datasets/logs/v2xr_mdd_r1_v1.smoke.log
nohup sh v2xr_mdd_reproduction/run_all.sh smoke >> "$log" 2>&1 < /dev/null &
tail -f "$log"
```

看到 `SMOKE COMPLETE` 后可用同一入口启动正式训练。

```sh
cd /home/cjm/OpenCOOD-main/cjmnet
log=/data/cjm/datasets/logs/v2xr_mdd_r1_v1.formal.log
nohup sh v2xr_mdd_reproduction/run_all.sh formal >> "$log" 2>&1 < /dev/null &
echo "PID=$! LOG=$log"
tail -f "$log"
```

按相同正式命令续跑。最新失败见输出目录的 `FAILURE.json`，每轮完成记录在 `epochs/`。看到 `COMPLETE R1-Fair` 后查看 `R0_R1_COMPARISON.md` 和 `METHOD_REPRODUCTION_REPORT.md`。官方原始配置路径及差异见 `CONFIG_COMPARISON.md`，实际模型和数据改动见 `OFFICIAL_SOURCE_AUDIT.md`。
