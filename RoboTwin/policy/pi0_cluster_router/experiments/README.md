# Router / LoRA 独立实验

服务器完整操作文档：[SERVER_ROUTER_ABLATIONS.md](../../../../SERVER_ROUTER_ABLATIONS.md)。

`make_config.py` 生成A–E独立配置；`run.sh` 启动单组；`run_queue.sh` 在两张卡上顺序执行五组。
原配置没有 `experiment` 字段时不会进入本目录的训练逻辑。

`analyze_weights.py` 分析有效LoRA增量和相对初始专家的变化；`trace_episode.py` 回放演示观测的路由权重。正式闭环成功率沿用本机DLS评测。
