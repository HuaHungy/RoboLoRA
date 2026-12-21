# 新五组 Router 实验：学习率与亲和度引导

本文是 `C_LR2 / C_LR2_ROUTER2 / C_LR4 / C_LR4_ROUTER2 / D_LR1 / E_LR1 / F8 / F32` 的服务器执行入口。旧 A–E 的配置、默认学习率和队列保持原样，旧实验见 [SERVER_ROUTER_ABLATIONS.md](SERVER_ROUTER_ABLATIONS.md)。本轮全部从 Pi0 base 和历史 Bank 开始，不从旧 Router checkpoint 续训。

## 1. 实验定义

| 版本 | 历史专家 | 新残差 | Router peak LR | LoRA peak LR | 正则与教师 |
|---|---|---|---:|---:|---|
| C_LR2 | 冻结8个 | 训练 | 1e-5 | 2e-5 | C 的 Top-3 熵 + 分组均衡 |
| C_LR2_ROUTER2 | 冻结8个 | 训练 | 2e-5 | 2e-5 | C 的 Top-3 熵 + 分组均衡 |
| C_LR4 | 冻结8个 | 训练 | 1e-5 | 4e-5 | C 的 Top-3 熵 + 分组均衡 |
| C_LR4_ROUTER2 | 冻结8个 | 训练 | 2e-5 | 4e-5 | C 的 Top-3 熵 + 分组均衡 |
| D_LR1 | 训练8个 | 无 | 1e-5 | 1e-5 | D 的 Top-3 熵 + 分组均衡 |
| E_LR1 | 训练8个 | 无 | 1e-5 | 1e-5 | D + pairwise |
| F8 | 训练8个 | 无 | 1e-5 | 1e-5 | E_LR1 + 8簇范围内的任务教师 |
| F32 | 训练32个 | 无 | 1e-5 | 1e-5 | E_LR1 + 32簇范围内的任务教师 |

共同设置：十任务各10条，共100条；全局 batch32；5000个优化步（不是5000个epoch）；训练 seed42；warmup500；Top-3；保存并保留1000/2000/3000/4000/5000。Pi0主干、视觉编码器、控制投射层全部冻结。共享归一化沿用同一100条数据。

Router 在500步附近达到 peak，之后按5000步余弦衰减。LoRA 学习率在整个 schedule 上乘比例：C_LR2 末期为 `5e-6`；C_LR2_ROUTER2 为 `5e-6/5e-6`；C_LR4 为 `2.5e-6/1e-5`；C_LR4_ROUTER2 为 `5e-6/1e-5`（前者为 Router，后者为残差 LoRA）。C 系列的残差缩放参数也属于 LoRA 优化器组。熵权重和分组均衡权重均为 `0.001`。这些设置与 C_LR2 保持一致，只有表中指定的学习率改变。

## 2. F8/F32 具体匹配的是什么

当前实现是**任务级离线亲和度教师**：

1. 使用十任务100条数据原先计算出的向量亲和度排名，已随代码保存为 `experiments/ten_task_cluster_ranking.csv`。分数来自目标动作窗口到聚类中心的距离，按窗口→轨迹→任务等权汇总，不以簇数据量排序。
2. 每个任务在允许的8或32簇中取分数最高的簇，转换为该 Bank 的专家下标。
3. 根据 `episodes.jsonl` 和 `source_episodes.jsonl` 把训练 prompt 映射到任务。训练 batch 内每个样本分别匹配，不给整个混合 batch 统一贴标签。
4. 在前2000步，为对应专家加 `log(2) * max(1-step/2000, 0)` 的 logit 偏置，并对**未加偏置的 logits**施加教师交叉熵，权重 `0.001 * max(1-step/2000, 0)`。
5. 从 step2000 起，偏置和教师损失都为零。评测时也全部关闭，MLP 仍根据实时图像/语言输入动态选 Top-3。

这里是固定强度的硬标签教师，confidence=1，不是校准的置信概率。`log(2)` 表示 softmax 前目标专家相对于其他专家的赔率最多乘2，不保证一定进入 Top-3，也不表示最终权重翻倍。同一任务所有窗口使用同一个教师簇；它**没有逐窗口在线计算新的动作向量亲和度**。原聚类编码需要未来动作及窗口末帧，不能直接用于在线评测；若要动作阶段级教师，需要另行构建逐窗口标签，本版没有实现这一扩展。

教师只使用训练数据。未知 prompt 不接受教师项；token 截断后若不同任务对应冲突的专家标签，生成配置会报错。配置记录排名、源数据元信息和 Bank 的 SHA256。

F32 将原8专家 `[4,23,25,8,3,6,31,19]` 原值保留，只增加其余24簇。这样不会因重新训练原8簇而改变比较起点。F32 的参数量和计算量仍明显增加，不能将结果差异全部归因于匹配范围。

## 3. 更新代码与资源

在服务器 **RoboLoRA 仓库根目录**执行；下文沿用同一个终端的变量：

```bash
git pull --ff-only origin main
export OPENPI_DATA_HOME="$PWD/transfer/openpi"
PY="$PWD/RoboTwin/policy/pi0/.venv/bin/python"
ROUTER="$PWD/RoboTwin/policy/pi0_cluster_router"
EXP="$ROUTER/experiments"
BANK8="$ROUTER/expert_bank/ten_top8_top3_lora_bank"
BANK32="$ROUTER/expert_bank/ten_all32_preserve_top8_lora_bank"
```

必须具备以下资源（不在 Git 中）：

- `data_clustering/data/merged/robotwin_ten_pi0_ee_subset10_seed42/`，含100个Parquet与完整meta。
- `RoboTwin/policy/pi0_ee_ten/assets/joint_pi0_ee_ten_lora/robotwin_ten_pi0_ee_subset10_seed42/` 下的 `norm_stats.json` 和 `provenance.json`。
- `$BANK8.npz`、`$BANK8.json`：原十任务8专家 Bank，不能使用五任务的 Bank。
- `transfer/openpi/openpi-assets/checkpoints/pi0_base/params/` 和 `transfer/openpi/big_vision/paligemma_tokenizer.model`。
- 已配置好的 Pi0 `.venv`。本阶段只训练；DLS评测拉回本机执行。
- F32 另外需要已训练的其余24簇 LoRA 模块或完整簇 checkpoint，不需要重新搬运32簇原始训练数据。

资源路径不同，在 `make_config.py` 中使用 `--base-config` 指向本机路径已修正的配置，或用 `--pretrained-params`、`--bank-path`、`--bank-metadata` 覆盖相应路径。生成配置含绝对路径，须在服务器生成，不能直接复制本机 generated JSON。

## 4. 先构建 F32 Bank（两种来源选一种）

已有独立 `.npz` 模块时，设置实际目录，文件名须为 `cluster_00_pi0_ee_lora.npz` 到 `cluster_31_pi0_ee_lora.npz`。程序只读取原8簇以外的24个：

```bash
MODULE_DIR="$PWD/LoRAHub-JAX/lora_modules/clusters"
JAX_PLATFORMS=cpu "$PY" "$EXP/build_all32_bank.py" \
  --reference-bank "$BANK8.npz" --reference-metadata "$BANK8.json" \
  --modules-dir "$MODULE_DIR" --output-prefix "$BANK32"
```

如果只有完整簇 checkpoint，改用下面命令，修改 `SUMMARY` 为真实完成记录；多次训练合并时可以重复传 `--training-summary`：

```bash
SUMMARY=/实际路径/all32训练目录/training_summary.json
JAX_PLATFORMS=cpu "$PY" "$EXP/build_all32_bank.py" \
  --reference-bank "$BANK8.npz" --reference-metadata "$BANK8.json" \
  --training-summary "$SUMMARY" --output-prefix "$BANK32"
```

summary 中 checkpoint 路径须在本服务器可访问；相对路径以 summary 所在目录为基准。工具在临时目录提取，不改动已有模块；完成后自动清理临时文件。两种方式均输出 `$BANK32.npz` 和 `$BANK32.json`，验证20个参数叶子、形状、专家ID与SHA256。已有同名输出时拒绝覆盖；成功构建后直接进入下一步，重做时使用新 `BANK32` 名称。

如果来源于完整 checkpoint，需为临时提取的24个模块和输出 Bank 预留空间。F32 Bank 约6.4GB；完整训练还需要梯度、Adam状态以及五个保留的checkpoint，实际磁盘和显存远大于单份Bank。

## 5. 配置生成、预处理与测试

```bash
for variant in C_LR2 C_LR2_ROUTER2 C_LR4 C_LR4_ROUTER2 D_LR1 E_LR1 F8; do
  JAX_PLATFORMS=cpu "$PY" "$EXP/make_config.py" --variant "$variant" \
    --bank-path "$BANK8.npz" --bank-metadata "$BANK8.json" || exit 1
done
JAX_PLATFORMS=cpu "$PY" "$EXP/make_config.py" --variant F32 \
  --bank-path "$BANK32.npz" --bank-metadata "$BANK32.json"

JAX_PLATFORMS=cpu "$PY" -m unittest discover -s "$EXP" -p 'test_*.py' -v
JAX_PLATFORMS=cpu "$PY" -m unittest discover -s "$ROUTER/tests" -p 'test_router_pipeline.py' -v
```

生成文件：`experiments/generated/<版本>.json`，不提交 Git。配置生成现在就检查 Bank 文件、SHA256及完整专家ID，不会先生成一个指向不存在Bank的F32配置。已有配置内容不同时拒绝覆盖；保存旧配置并使用 `--output` 指定新文件，启动时同时指定 `CONFIG` 和新的 `RUN_NAME`。下面的标准队列使用默认 generated 文件名。

准备共享归一化并复核 Bank：

```bash
for variant in C_LR2 C_LR2_ROUTER2 C_LR4 C_LR4_ROUTER2 D_LR1 E_LR1 F8 F32; do
  VARIANT="$variant" STAGE=prepare bash "$EXP/run.sh" || exit 1
done
```

七个8专家版本单卡两步测试，F32用两卡两步测试（全局batch仍32）：

```bash
for variant in C_LR2 C_LR2_ROUTER2 C_LR4 C_LR4_ROUTER2 D_LR1 E_LR1 F8; do
  VARIANT="$variant" GPU_IDS=0 RUN_NAME="router_ablation_${variant}_smoke" \
    bash "$EXP/run.sh" --train-steps 2 --save-interval 1 --keep-period 1 || exit 1
done
VARIANT=F32 GPU_IDS=0,1 FSDP_DEVICES=2 RUN_NAME=router_ablation_F32_smoke \
  bash "$EXP/run.sh" --train-steps 2 --save-interval 1 --keep-period 1
```

只有所有检查通过后再启动正式队列；smoke失败时查看对应run日志，不要继续下一节。smoke使用独立目录，不混入正式5000步结果。重复smoke需使用新run名称或先保留/清理旧smoke目录。

三个 C 学习率扩展不加入原有五组队列，建议在空闲 GPU 上单独运行，避免改变原队列的实验顺序：

```bash
for variant in C_LR2_ROUTER2 C_LR4 C_LR4_ROUTER2; do
  VARIANT="$variant" GPU_IDS=0 \
    RUN_NAME="router_ablation_${variant}_ten100_b32_s5000" \
    bash "$EXP/run.sh"
done
```

如果要并行测试，必须给每个版本分配不同 GPU，并为每个版本使用独立 `RUN_NAME`。三组都从 `pi0_base` 和同一个8专家 Bank 开始，不能从 C_LR2 checkpoint 续训，否则学习率对比会混入不同的优化器状态。

F32同时训练32个历史专家，约16亿个LoRA参数，pairwise也从28对增加到496对/层/组。两卡不保证一定能装下batch32；必须以实际smoke为准。若8专家单卡也不足，改为每次两卡运行一组，使用 `GPU_IDS=0,1 FSDP_DEVICES=2`，不要启动下面的双队列。CPU小模型测试不能替代实际GPU显存验证。

## 6. 运行本次五组队列

确认两张GPU空闲、所有smoke通过。此处使用 **`run_lr_matching_queue.sh`**；`run_queue.sh` 仍然是旧 A–E 队列。

队列安排：GPU0：C_LR2→E_LR1；GPU1：D_LR1→F8；两边都成功完成后，两卡共同运行F32。任何一条队列失败都会阻止F32启动。队列锁只防止同日志目录的重复启动，不替你停止其他训练进程。

```bash
mkdir -p experiment_logs/lr_matching
DRY_RUN=1 GPU_FIRST=0 GPU_SECOND=1 LOG_DIR="$PWD/experiment_logs/lr_matching" \
  bash "$EXP/run_lr_matching_queue.sh"

nohup env GPU_FIRST=0 GPU_SECOND=1 LOG_DIR="$PWD/experiment_logs/lr_matching" \
  bash "$EXP/run_lr_matching_queue.sh" \
  > experiment_logs/lr_matching/queue.log 2>&1 &
echo $!
```

`DRY_RUN=1` 只打印调度顺序，不加载模型。查看日志：

```bash
tail -f experiment_logs/lr_matching/queue.log
tail -f experiment_logs/lr_matching/router_F8.log
```

运行目录统一为 `RoboTwin/policy/pi0_cluster_router/runs/router_ablation_<版本>_ten100_b32_s5000/`。运行记录中会固定实际FSDP配置。若中断，只对同一版本、同一配置续训，例如（先确认原进程已退出）：

```bash
VARIANT=F8 GPU_IDS=1 bash "$EXP/run.sh" --resume
VARIANT=F32 GPU_IDS=0,1 FSDP_DEVICES=2 bash "$EXP/run.sh" --resume
```

两条续训示例按实际中断版本选择，不要并行占同一张卡。换数据、学习率、Bank、FSDP时使用新run名称，不复用旧优化器状态。

## 7. 必看监测与评测

每个run下 `reports/experiment_metrics.jsonl` 保存FM、辅助损失、两组LR与梯度、逐组Top-3权重和频率。F8/F32额外检查：

- `matching_valid_fraction`：当前训练数据应为1；小于1需检查prompt与数据元信息。
- `matching_bias`：早期接近0.693，线性衰减；完成2000次更新之后为0。
- `matching_loss`：早期非零，step2000起为0。日志是区间均值，因此标为2000的那行仍可能包含前面区间的非零值，下一日志区间应为0。
- 不能只看加教师后的路由熵；结合2000步后的无教师路由与闭环成功率，判断MLP是否真正学会选择。

训练后分析示例：

```bash
RUN="$ROUTER/runs/router_ablation_F8_ten100_b32_s5000"
JAX_PLATFORMS=cpu "$PY" "$EXP/analyze_weights.py" --run-dir "$RUN" --step 5000
CUDA_VISIBLE_DEVICES=0 "$PY" "$EXP/trace_episode.py" \
  --run-dir "$RUN" --step 5000 --episode 0 --stride 10
```

评测包保留run_config、checkpoint的params/assets/_CHECKPOINT_METADATA；可不传train_state，但那样不能续训。D/E/F版本的checkpoint包含已经更新的历史专家，评测恢复后不能再用原始Bank覆盖。

将包拉回现有DLS本机，按 [旧文档第7节](SERVER_ROUTER_ABLATIONS.md#7-沿用本机dls闭环评测)执行十任务各20次、seed0、相同fixtures并保存视频。替换run目录和output-tag为本次版本；GitHub代码不包含本机DLS环境，因此服务器本轮以训练为主。

本轮回归覆盖旧路径、五个新版本的小模型JIT训练/梯度/恢复、教师退出与评测无偏置，以及32专家Bank构建。真实32专家权重和服务器全尺寸batch32尚需现场smoke验证。
