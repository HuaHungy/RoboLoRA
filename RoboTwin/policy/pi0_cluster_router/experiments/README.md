# Router / LoRA 独立实验

服务器完整操作文档：[SERVER_ROUTER_ABLATIONS.md](../../../../SERVER_ROUTER_ABLATIONS.md)。

`make_config.py` 生成A–E独立配置，以及 `C_LR2`、`D_LR1`、`E_LR1`、`F8`、`F32` 五个新增小版本；`run.sh` 启动单组；`run_queue.sh` 在两张卡上顺序执行旧五组。
原配置没有 `experiment` 字段时不会进入本目录的训练逻辑。

`C_LR2` 将残差 LoRA 的 peak LR 设为 Router 的2倍；`D_LR1` 和 `E_LR1` 将历史 LoRA 与 Router 设为相同 LR。`F8`/`F32` 在对应专家 Bank 内使用离线 affinity ranking 生成的 prompt 教师，只在训练前2000步给目标专家临时偏置和小的交叉熵，评测时关闭。完整服务器命令、32专家 Bank 要求和 teacher 监测指标见仓库根目录的 `SERVER_ROUTER_ABLATIONS.md`。

`analyze_weights.py` 分析有效LoRA增量和相对初始专家的变化；`trace_episode.py` 回放演示观测的路由权重。正式闭环成功率沿用本机DLS评测。
