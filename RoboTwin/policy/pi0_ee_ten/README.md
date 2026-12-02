# 十任务 Baseline100：Pi0 末端 LoRA 联合训练

该入口训练一个十任务联合 Pi0 模型。数据集总计 100 条完整轨迹，每个任务固定抽取 10 条；使用双臂世界坐标末端表示 `xyz + wxyz + gripper`，原始 16 维，进入 Pi0 后补齐到 32 维。

任务：

- 原五任务：`adjust_bottle`、`click_alarmclock`、`place_can_basket`、`place_container_plate`、`rotate_qrcode`
- 新增五任务：`handover_block`、`lift_pot`、`open_laptop`、`stack_blocks_two`、`shake_bottle`

新增任务覆盖双臂交接、双臂协同抬升、铰接物体、精细堆叠和周期动态。数据使用 seed 42 无放回抽样，源轨迹编号保存在合并数据集的 `meta/source_episodes.jsonl` 和 `meta/subset_summary.json`。

固定训练设置：全局 batch 32，5,000 optimizer steps，峰值学习率 `1e-5`，warmup 500，action horizon 50。采用 OpenPI 官方 Pi0 LoRA 冻结规则：冻结 Gemma 基座，训练 LoRA、视觉编码器和控制投射层。`save_interval=1000` 且 `keep_period=1000`，因此保留 1000、2000、3000、4000、5000 五个完整 checkpoint。

服务器启动命令与数据放置方式见仓库根目录 `TEN_TASK_BASELINE100_B32.md`。

## 末端逆解

当前评测只使用阻尼最小二乘（DLS）逆解。每个DLS解都会经过URDF正运动学误差检查；DLS无法满足位置或旋转误差阈值时，回退到RoboTwin原生MotionGen，避免直接丢弃动作。LM、IK-Geo、TRAC-IK和cuRobo-IK实验代码及第三方构建环境已经移除。

十任务DLS入口：

```bash
bash RoboTwin/policy/pi0_ee_ten/launch_dls_ten_tasks.sh
```

100条数据的5000、10000、20000检查点使用同一批固定种子和指令进行对比：

```bash
bash RoboTwin/policy/pi0_ee_ten/launch_dls_checkpoint_suite.sh
```

该入口每个任务评测20次并保存视频。5000、10000、20000必须来自同一个`s20000`连续训练运行。

## Baseline500检查点

以下脚本从两个私有ModelScope仓库下载全部9个eval-only检查点，逐个校验SHA256，并解压到对应运行目录：

```bash
ms-hub login
bash RoboTwin/policy/pi0_ee_ten/download_baseline500_checkpoints.sh
```

下载内容包括：

- `pi0_ten_baseline500_b32_s5000`：1000、2000、3000、4000、5000；
- `pi0_ten_baseline500_b32_s20000`：5000、10000、15000、20000。
