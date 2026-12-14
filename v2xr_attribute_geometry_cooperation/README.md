# I0–I3 属性级跨车几何互补与几何嵌入聚焦

I0 复现 G3。I1 只增加属性级概率池化，I2 只增加几何嵌入聚焦，I3 同时启用。四组均保留原来的几何注意力、16 维描述符和首尺度嵌入位置。第 1 轮走相同的训练路径。进入第 2 轮后开启组别指定的通路。

- [方法与诊断](METHOD_DESIGN.md)
- [训练、评测及判断标准](EXPERIMENT_PROTOCOL.md)

## 服务器入口

在压缩包的解包目录执行。默认使用已有 Conda 解释器，结果写入 `$HOME/cjm_logs/v2xr_attribute_geometry_cooperation`。旧实验的结果目录只读。比较历史 G3 和 G0 时，若目录探测不匹配，用 `I_G_ROOT` 指向原 G 运行根目录。D1 历史结果路径可通过 `I_D_ROOT` 指定。

```sh
export I_OUT="$HOME/cjm_logs/v2xr_attribute_geometry_cooperation"
GPU_LIST=4,5,6,7 nohup sh v2xr_attribute_geometry_cooperation/run_i_series.sh >> i_launcher.log 2>&1 &
tail -F "$I_OUT/run_i_series.log"
```

卡号按 I0、I1、I2、I3 排列。每个进程只暴露对应物理卡，内部用逻辑设备 0。一组失败时，日志记录阶段、原始跟踪、退出码或信号及未启动阶段。其他组可继续。后台启动的外层错误先查看 `i_launcher.log`。

```sh
# 单独启动 I3
TASK=I3 GPU_LIST=4,5,6,7 sh v2xr_attribute_geometry_cooperation/run_i_series.sh

# 恢复 I3。用同一源码和输出目录
TASK=I3 RESUME=1 GPU_LIST=4,5,6,7 sh v2xr_attribute_geometry_cooperation/run_i_series.sh

# 仅评测、仅汇总、查询、打包
TASK=I3 MODE=eval RESUME=1 sh v2xr_attribute_geometry_cooperation/run_i_series.sh
MODE=report sh v2xr_attribute_geometry_cooperation/run_i_series.sh
MODE=status sh v2xr_attribute_geometry_cooperation/run_i_series.sh
MODE=pack sh v2xr_attribute_geometry_cooperation/run_i_series.sh
```

默认 `all` 依次运行预检、全部合成测试、真实烟测、训练及评测。四组和机制审计全部完成后生成结果包。归档路径为 `$I_OUT/archives/`。结果包包含完整批次记录、逐帧各冻结臂预测与匹配、逐目标概率与权重以及门控分层统计。权重与优化器二进制留在运行端。将 `I_PACK_CHECKPOINTS=1` 加在打包命令前可一并归档。脚本不启动二十轮正式训练。

## 实现

- `model.py` 在冻结 G3 前向上接入两个开关，`attribute_pooling.py` 和 `focus.py` 实现对应算子。
- `training.py`、`evaluate.py` 和 `scheduler.py` 复用已验证的短筛、完整轮次恢复、逐帧评测及日志机制。
- `diagnostics.py`、`mechanism.py`、`analyze.py` 和 `research.py` 校验并汇总属性权重、聚焦响应、检测变化和因子交互。
- `SOURCE_SHA256.json` 固定新增代码、冻结 G/D/E 依赖和用于打包的原 G 源码档案身份。服务器原始权重、官方运行时和数据通过原合同读取。
