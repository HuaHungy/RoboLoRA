# Router / LoRA 独立实验

本轮新五组服务器操作：[SERVER_ROUTER_LR_MATCHING.md](../../../../SERVER_ROUTER_LR_MATCHING.md)。
旧 A–E 操作：[SERVER_ROUTER_ABLATIONS.md](../../../../SERVER_ROUTER_ABLATIONS.md)。

`make_config.py` 生成A–E独立配置，以及 `C_LR2`、`D_LR1`、`E_LR1`、`F8`、`F32` 五个新增小版本；`run.sh` 启动单组；`run_queue.sh` 执行旧五组；`run_lr_matching_queue.sh` 执行新五组，待两条单卡队列均结束后才用两卡启动F32。
原配置没有 `experiment` 字段时不会进入本目录的训练逻辑。

`C_LR2` 将残差 LoRA 的 peak LR 设为 Router 的2倍；`D_LR1` 和 `E_LR1` 将历史 LoRA 与 Router 设为相同 LR。`F8`/`F32` 使用离线任务 affinity 排名生成 prompt 教师，只在训练前2000步给目标专家临时偏置和交叉熵，评测时关闭。这是任务级教师，同一任务所有窗口共享目标簇，不是逐窗口在线相似度计算。

`build_all32_bank.py` 保留原8专家并加入其余24个；支持独立NPZ模块或完成的训练summary，输出到新文件，避免覆盖旧Bank。新文档包含配置、校验、smoke、后台队列、续训、监测和评测步骤。

`analyze_weights.py` 分析有效LoRA增量和相对初始专家的变化；`trace_episode.py` 回放演示观测的路由权重。正式闭环成功率沿用本机DLS评测。
