# 十任务100条数据：独立 Router / LoRA 小版本实验

本批实验用于区分「历史专家是否需要继续微调」「路由是否过于平均」和「专家是否在微调中趋同」。原有配置、入口和默认参数更新范围保留。只有配置中明确包含 `experiment` 才会启用新训练器和损失。暂不替换现有 Ours。

本次新增的五个小版本是 `C_LR2`、`D_LR1`、`E_LR1`、`F8` 和 `F32`。它们都从相同的 pi0 基础权重和原始 Bank 重新开始，不能从旧 A--E 或旧 Ours checkpoint 续训。

## 1. 五个独立版本

| 版本 | 历史8专家 | 新残差LoRA | Router正则 | 专家pairwise正则 |
|---|---|---|---|---|
| A | 冻结 | 训练 | 原有均衡项 | 无 |
| B | 继续训练 | 不创建 | 原有均衡项 | 无 |
| C | 冻结 | 训练 | 选中权重熵 + 分组均衡 | 无 |
| D | 继续训练 | 不创建 | 选中权重熵 + 分组均衡 | 无 |
| E | 继续训练 | 不创建 | 选中权重熵 + 分组均衡 | 有 |

A用于本次受控对照，保留原算法目标和可训练范围；也使用新日志和分组优化器（两组LR相同）。B/D/E训练Router和历史A/B，不创建新的残差A/B或残差缩放参数。所有版本都冻结Pi0基础权重、视觉编码器和控制投射层。

当前固定专家顺序为 `[4,23,25,8,3,6,31,19]`，延续十任务实验的8专家Bank。不会自动把已训练的32专家全部加入。生成配置时记录Bank SHA256，prepare验证实际文件及顺序，防止不同实验误用不同起点。

版本比较：A→B检查直接微调专家的效果；A→C、B→D检查路由正则；D→E检查pairwise附加效果。A→B同时改变可训练参数量和LoRA学习率，不能把差异全部归因于取消残差。需要单独控制LR时，生成B的新配置指定 `--lora-lr-scale 1.0` 并使用新运行名称。

## 2. 损失与监测定义

共同主目标是Pi0 flow matching。C/D/E附加：

```text
L = L_FM + 0.001 * L_group_balance
    + ramp * (0.001 * L_selected_entropy + lambda_pair * L_pair)
ramp = min(completed_update / 500, 1)
lambda_pair = 0.001（仅E；其他为0）
```

- 熵：每个样本、每个LoRA组，在实际选中的Top-3内计算 `-sum(w log w)/log(3)`，再平均。最小化它会惩罚平均的选择，鼓励更明确的选择；它本身不能防止所有样本都选同一专家。
- 分组均衡：先对全部8专家logits求softmax，再在batch内平均；每组计算 `8*sum(mean_probability²)-1`，最后对10组平均。避免某些组各自塌缩、合并统计后却看似均衡。与熵项配合，但不保证每个任务都应均匀使用专家。
- Pairwise：对每个Transformer block、每个A/B组的有效更新 `W_k=A_k B_k`，惩罚专家对 `max(cos(W_i,W_j)-0.8,0)²`，平均后加入E。通过低秩Gram恒等式计算，不构造大尺寸密集W。保留合理相似性，不强迫正交；完全相同的专家是余弦的驻点，不能靠此项打破完全对称初始化。
- A/B仍使用原有跨batch与组的均衡项。历史专家冻结时不添加pairwise常数损失。

相似度须区分两种量：①相对基础模型的有效LoRA增量 `AB`；②本次新任务微调带来的变化 `A_tB_t-A_0B_0`。不能用 `(A_t-A_0)(B_t-B_0)` 代替②。原始A/B余弦、参数std不变都不能证明专家功能一致或训练已收敛。本批pairwise作用于①，分析脚本同时报告①②；如果①一直低于阈值，E的pairwise会为零，应根据诊断再决定是否调整阈值。

每50步记录FM/辅助损失、熵、均衡、pairwise、两组LR与梯度范数、各组专家Top-3频率和权重。另提供逐episode观测回放和有效增量矩阵。离线回放只说明给定演示观测时的路由行为，不能代替闭环评测。

## 2.1 本次新增版本的定义

| 版本 | 历史 Bank | 残差 LoRA | LoRA peak LR / Router peak LR | 额外项 |
|---|---|---|---:|---|
| `C_LR2` | 冻结8专家 | 训练 | **2.0**（`2e-5 / 1e-5`） | C 的熵和分组均衡 |
| `D_LR1` | 训练8专家 | 不使用 | **1.0** | D 的熵和分组均衡 |
| `E_LR1` | 训练8专家 | 不使用 | **1.0** | E 的熵、分组均衡和 pairwise |
| `F8` | 训练8专家 | 不使用 | **1.0** | E + 8专家内的亲和度教师 |
| `F32` | 训练32专家 | 不使用 | **1.0** | E + 32专家内的亲和度教师 |

`C_LR2` 只改变 C 的残差 LoRA 学习率；旧 `C` 仍为1.0。`D_LR1`、`E_LR1` 只改变历史 LoRA 学习率；旧 `D/E` 仍保持0.5。所有版本的 Router peak LR 都是 `1e-5`，使用相同的500步 warmup和余弦衰减。

亲和度教师不是评测时的固定路由。配置生成时读取当前十任务数据的 `episodes.jsonl` 和 `source_episodes.jsonl`，将每条训练 prompt 映射到对应 benchmark，再从 `per_task_cluster_ranking.csv` 选出允许 Bank 中排名最高的簇。训练前2000步使用最多 `log(2)` 的目标 logit 偏置，同时加入权重 `1e-3` 的教师交叉熵；两项都线性衰减到零。未匹配 prompt 的样本不会加教师项，并记录 `matching_valid_fraction`。评测没有训练标签和偏置，仍由 MLP 根据实时图像/语言前缀输出动态 Top-3。

## 3. 服务器已有资源与代码更新

在服务器仓库根目录执行；示例不绑定仓库绝对路径：

```bash
git pull --ff-only origin main
export OPENPI_DATA_HOME="$PWD/transfer/openpi"
PY="$PWD/RoboTwin/policy/pi0/.venv/bin/python"
EXP="$PWD/RoboTwin/policy/pi0_cluster_router/experiments"
```

必须已有：

```text
data_clustering/data/merged/robotwin_ten_pi0_ee_subset10_seed42/  # 10任务各10条
RoboTwin/policy/pi0_ee_ten/assets/joint_pi0_ee_ten_lora/
  robotwin_ten_pi0_ee_subset10_seed42/{norm_stats.json,provenance.json}
RoboTwin/policy/pi0_cluster_router/expert_bank/
  ten_top8_top3_lora_bank.npz
  ten_top8_top3_lora_bank.json
transfer/openpi/openpi-assets/checkpoints/pi0_base/params/
transfer/openpi/big_vision/paligemma_tokenizer.model
RoboTwin/policy/pi0/.venv/
```

继续使用原100条数据及共享归一化，不重新抽样，不需要32簇原始数据。`--reuse-bank`不会重训专家，也不需要Bank元数据中服务器旧路径指向的独立簇检查点。本次Git提交只包含代码和文档，不包含上述数据、权重和统计文件。

如果服务器只有早期Bank，请先从原十任务训练目录找到这份8专家Bank及配套JSON，保持二者对应；不要用五任务的8专家Bank。基础权重不在默认位置时，在下面make_config命令加 `--pretrained-params /实际路径/params`。Bank位置不同则同时传 `--bank-path` 和 `--bank-metadata`。

`F32` 需要已经训练完的32个簇 LoRA，并准备一个包含全部32个专家的 `.npz` Bank 与配套 `.json`。如果服务器只有32个簇的原始 checkpoint，先按32簇训练脚本生成 Bank；如果已经有可复用 Bank，下面命令直接用 `--bank-path`、`--bank-metadata` 指向它。`F8` 继续使用仓库中的 `ten_top8_top3_lora_bank.*`。

## 4. 生成配置与检查

```bash
for variant in A B C D E; do
  JAX_PLATFORMS=cpu "$PY" "$EXP/make_config.py" --variant "$variant"
done

JAX_PLATFORMS=cpu "$PY" -m unittest discover \
  -s "$EXP" -p 'test_*.py' -v

VARIANT=B STAGE=prepare GPU_IDS=0 bash "$EXP/run.sh"
```

配置写入 `experiments/generated/{A,B,C,D,E}.json`（忽略Git），按当前服务器解析数据位置。已有不同内容的配置会拒绝覆盖；变更超参数时使用 `--output` 新文件，并在启动时指定 `CONFIG=/绝对路径/new.json` 和新的 `RUN_NAME`。

固定：全局batch32、5000优化步、保存并保留1000/2000/3000/4000/5000、训练seed42、warmup500、Router peak LR=`1e-5`、余弦衰减到`2.5e-6`。A/C残差LR与Router相同；B/D/E历史专家LR为Router的0.5倍（peak=`5e-6`、末期=`1.25e-6`）。两组独立AdamW，经同一全局梯度裁剪；不是顺序叠加两个会漏传梯度的masked optimizer。

先做独立两步smoke test：

```bash
VARIANT=B GPU_IDS=0 RUN_NAME=router_ablation_B_smoke \
  bash "$EXP/run.sh" --train-steps 2 --save-interval 1 --keep-period 1
VARIANT=E GPU_IDS=0 RUN_NAME=router_ablation_E_smoke \
  bash "$EXP/run.sh" --train-steps 2 --save-interval 1 --keep-period 1
```

## 4.1 生成并检查新五个版本

先生成不依赖教师的三个学习率版本：

```bash
for variant in C_LR2 D_LR1 E_LR1; do
  JAX_PLATFORMS=cpu "$PY" "$EXP/make_config.py" --variant "$variant"
done
```

`F8` 会从仓库内的8专家 Bank 生成 prompt 教师表：

```bash
JAX_PLATFORMS=cpu "$PY" "$EXP/make_config.py" --variant F8
```

`F32` 的 Bank 路径因服务器打包位置而异。先设置实际路径，再生成配置；JSON 必须声明相同的 `cluster_order`、`num_experts=32` 和 Bank SHA256：

```bash
export BANK32_NPZ="$PWD/RoboTwin/policy/pi0_cluster_router/expert_bank/ten_all32_lora_bank.npz"
export BANK32_JSON="$PWD/RoboTwin/policy/pi0_cluster_router/expert_bank/ten_all32_lora_bank.json"
# 如果需要由 prepare 从32个簇 checkpoint 重建 Bank，另外设置：
# export BANK32_SUMMARY=/实际路径/all32/training_summary.json
JAX_PLATFORMS=cpu "$PY" "$EXP/make_config.py" --variant F32 \
  --bank-path "$BANK32_NPZ" --bank-metadata "$BANK32_JSON"
```

如果需要由 `prepare` 从32个簇 checkpoint 重建 Bank，在上面命令末尾再追加 `--cluster-training-summary "$BANK32_SUMMARY"`。

如果32簇 Bank 不在仓库目录，只需替换这两个变量。`make_config.py` 会拒绝少于32个专家、顺序不一致或缺失 affinity 排名的配置；生成后的 `experiments/generated/*.json` 不提交到 Git。

五个版本都应先做两步 smoke test：

```bash
for variant in C_LR2 D_LR1 E_LR1 F8; do
  VARIANT="$variant" GPU_IDS=0 RUN_NAME="router_ablation_${variant}_smoke" \
    bash "$EXP/run.sh" --train-steps 2 --save-interval 1 --keep-period 1
done
VARIANT=F32 GPU_IDS=0 RUN_NAME=router_ablation_F32_smoke \
  CONFIG="$EXP/generated/F32.json" bash "$EXP/run.sh" \
  --train-steps 2 --save-interval 1 --keep-period 1 --reuse-bank
```

最后一条命令要求 `F32` Bank 已完整存在；它不会重新抽取簇 LoRA。

B/D/E同时训练8套历史专家，优化器状态与梯度明显多于原来单套残差，单卡batch32的显存和速度需要实测。E还增加pairwise计算。若单卡不足，设置 `GPU_IDS=0,1 FSDP_DEVICES=2` 用两卡训练一组，全局batch仍为32，此时不要并行另一组。

## 5. 后台训练

确认smoke通过且两张卡均空闲后，可一次挂起五组队列：GPU0顺序跑A→B→D，GPU1顺序跑C→E。同一队列内不会重复占用同一张卡，某组失败则停止所在队列并保留日志。

```bash
mkdir -p experiment_logs
nohup env GPU_FIRST=0 GPU_SECOND=1 LOG_DIR="$PWD/experiment_logs" \
  bash "$EXP/run_queue.sh" > experiment_logs/queue.log 2>&1 &
```

如果只想先跑B，单独使用下面命令（不要与上面的完整队列同时启动）：

```bash
nohup env VARIANT=B GPU_IDS=0 bash "$EXP/run.sh" > experiment_logs/router_B.log 2>&1 &
```

每组输出 `RoboTwin/policy/pi0_cluster_router/runs/router_ablation_<版本>_ten100_b32_s5000/`。查看 `tail -f experiment_logs/router_B.log`。续训保持同一配置和run目录，追加 `--resume`；不能从旧Ours优化器状态或其他版本续训，五组都从相同基础权重与原始Bank开始。

## 6. 训练后分析

以B为例，在GPU空闲时运行episode路由回放：

```bash
RUN="$PWD/RoboTwin/policy/pi0_cluster_router/runs/router_ablation_B_ten100_b32_s5000"
JAX_PLATFORMS=cpu "$PY" "$EXP/analyze_weights.py" --run-dir "$RUN" --step 5000
CUDA_VISIBLE_DEVICES=0 "$PY" "$EXP/trace_episode.py" \
  --run-dir "$RUN" --step 5000 --episode 0 --stride 10
```

输出：

- `reports/experiment_metrics.jsonl`：训练期间统计，step为训练器的已完成更新计数；日志点是区间均值。
- `reports/weights_5000/`：每组每层及汇总有效增量/本次变化余弦CSV、范数与热图。冻结Bank的本次变化方向为零，CSV用NaN表示未定义，不解读为不相似。
- `reports/routes_step5000_episode0/`：逐帧Top-3簇ID、权重、热图；其他任务按数据集 `meta/episodes.jsonl` 选episode，不假设episode编号即任务编号。

可对1000/2000/3000/4000/5000分别分析。不要仅看总loss：正则项可能增加总loss但改善路由，FM下降也不保证控制成功率提高。结合路由熵、各组利用率、实际增量相似度与闭环成功率判断。

## 7. 沿用本机DLS闭环评测

训练后的完整 `params` 已包含更新后的Bank（B/D/E），恢复时不能重新用原始Bank覆盖。评测必须使用新代码与该运行的 `run_config.json`，模型才会正确创建无残差结构。复制整个run目录最简单；如只传评测包，保留 `run_config.json`、checkpoint的 `params/`、`assets/`、`_CHECKPOINT_METADATA`，可以省去 `train_state/`，但该包不能用于续训。另保留原始Bank及JSON用于相似度对照。

现有本机已验证的DLS评测、固定episode fixtures和视频保存流程继续使用；GitHub早期仿真代码与本机DLS实现存在差异，本次不顺带替换这些环境文件。建议服务器只训练，拉回当前本机评测，避免把求解器变化混入方法比较。搬运后将run_config中绝对资源路径映射为本机对应路径，保留实验字段和Bank SHA256。

在当前具备 `evaluate_dls_checkpoints.py` 的本机仓库根目录：

```bash
RoboTwin/policy/pi0/.venv/bin/python \
  RoboTwin/policy/pi0_cluster_router/evaluate_dls_checkpoints.py \
  --run-dir RoboTwin/policy/pi0_cluster_router/runs/router_ablation_B_ten100_b32_s5000 \
  --steps 5000 --seed 0 --episodes 20 --gpu 0 \
  --fixture-run-dir RoboTwin/policy/pi0_ee_ten/runs/pi0_ten_baseline100_b32_s20000 \
  --fixture-step 15000 --output-tag ablation_B_dls_fixture15000
```

换成各版本目录和对应output-tag即可。每组十任务各20次、相同seed0与fixtures、相同DLS配置，保存视频。初筛先比较5000步；需要时追加其他检查点。不要用演示回放指标代替这200次闭环测试。

## 8. 保留和删除

新逻辑集中在 `pi0_cluster_router/experiments/`。共享模型仅增加默认开启的残差开关；原入口仅在发现 `experiment` 时转入新逻辑。旧配置无需修改，旧参数结构保持不变。无收益时可以删除对应 `experiments/generated/<版本>.json` 和实验运行目录；删除整个experiments目录前，先删除公共入口的显式实验分支，或确保不再加载实验配置/检查点。

本地已完成CPU小模型真实前向、梯度更新、恢复测试及旧路径回归；未在服务器硬件上执行全尺寸batch32训练。显存、吞吐与成功率以服务器smoke和后续闭环评测为准。
