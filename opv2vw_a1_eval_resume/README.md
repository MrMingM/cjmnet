# OPV2V-w A1 测试续跑补丁

原入口在正式雾天评测前，要求天气目录内每辆车的 YAML 时间戳序列完全相同。实际评测只需要官方晴天加载器选中的场景、车辆、时间戳对应的天气点云。补丁沿用对应的晴天位姿和真值，按原相对路径替换天气点云。多出的文件不影响配对，天气 YAML 缺失但点云齐全时仍可用于固定晴天真值评测。存在但目标内容不同的天气 YAML 记入核对表。缺少或无法读取必要点云、已提供位姿冲突、或元数据无法解析时停止，保留缺项清单。

补丁保留原源码校验、两组五轮检查点、晴天验证和原始出框评测逻辑。仅从锁定的第五轮权重评测。输出写入原运行目录下的 `eval_resume_v2/`。继续执行同一命令可复用已完成的天气评测。

```sh
cd /home/cjm
unzip -n /home/cjm/opv2vw_a1_eval_resume.zip
export OPV_RUN=/data/new_disk/cjm/opv2v-runs/opv2vw-a1-verify-v1
export OPV_GPU=3
nohup sh /home/cjm/opv2vw_a1_eval_resume/run_eval_resume.sh >>"$OPV_RUN.eval-resume.log" 2>&1 </dev/null &
tail -F "$OPV_RUN.eval-resume.log"
```

若原源码放在其他目录，设置 `OPV_SOURCE`。晴天测试集默认由原训练合同定位，必要时设 `OPV_CLEAN_TEST`。天气根目录变更时设 `OPV_TEST_WEATHER`，每种天气仍应位于该目录的 `<weather>/test` 下。

完成后回传 `eval_resume_v2/FINAL_REPORT.md`、`eval_resume_v2/FINAL_RESULTS.json`、`eval_resume_v2/TEST_ALIGNMENT.json`。若配对失败，回传 `eval_resume_v2/TEST_ALIGNMENT_FAILED.json` 和启动日志末尾。
