# 十任务 Top-8 簇 LoRA 与 Ours Batch-32 训练

本文用于服务器从当前 GitHub `main` 完成两阶段实验：先用十任务向量亲和度排名前八的历史动作簇训练独立 LoRA，再分别用十任务100条和500条联合数据训练 Top-3 MLP Router 与残差 LoRA。

## 1. 固定实验定义

前八簇及顺序固定为：

```text
4, 23, 25, 8, 3, 6, 31, 19
```

该顺序来自500条目标数据的轨迹内、任务间等权向量亲和度；100条数据的前八集合完全相同。专家 Bank、Router 输出和检查点元数据都依赖该顺序，训练中不要改序。

| 阶段 | 数据 | 全局 batch | 优化长度 | 保存 |
|---|---:|---:|---:|---:|
| 簇 LoRA | 每簇训练窗口 | 32 | 每簇20个数据轮次 | 仅保留各簇最终完整检查点 |
| Ours-100 | 十任务各10条，共100条 | 32 | 10,000 step | 2k、4k、6k、8k、10k |
| Ours-500 | 十任务各50条，共500条 | 32 | 10,000 step | 2k、4k、6k、8k、10k |

用户原描述“训练10000轮、每20000轮保存一次”在数值上无法产生周期检查点。当前实现按最可能的意图采用**每2,000步保存一次**。如确实只需要10,000步最终检查点，可把 `--save-interval` 和 `--keep-period` 都改为10000。

簇 LoRA 继续使用原方案的 LoRA-only 训练范围：20个参数叶子、10组A/B；Pi0主干、视觉编码器与控制投射层冻结。batch从8改到32后仍按20个数据轮次计算步数，warmup从100步按样本量等比例改为25步，学习率保持 `1e-5`。

Ours阶段冻结Pi0主干、视觉编码器和8个历史专家，只联合训练MLP Router、残差LoRA A/B及缩放eta。100条与500条实验分别加载各自的共享32维归一化。

## 2. GitHub版本要求

服务器必须先更新到包含本文和以下入口的提交：

```text
RoboTwin/policy/pi0_cluster_lora/config_ten_top8_b32.json
RoboTwin/policy/pi0_cluster_lora/run_ten_top8_b32.sh
RoboTwin/policy/pi0_cluster_router/config_ten_top8_baseline100_b32_s10000.json
RoboTwin/policy/pi0_cluster_router/config_ten_top8_baseline500_b32_s10000.json
RoboTwin/policy/pi0_cluster_router/run_ten_top8_b32_s10000.sh
RoboTwin/policy/pi0_ee_ten/
```

```bash
cd /workspace/RoboLoRA
git pull origin main
git log -1 --oneline
```

旧GitHub版本只支持五任务Router，并缺少 `pi0_ee_ten`。本次更新把Router任务集合改为配置驱动，同时保持旧五任务配置兼容。Router公式、Top-3直通梯度、负载均衡和残差LoRA公式没有改变。

## 3. 外部数据与权重

服务器应已有十任务100条和500条数据：

```text
data_clustering/data/merged/robotwin_ten_pi0_ee_subset10_seed42/
data_clustering/data/merged/robotwin_ten_pi0_ee_subset50_seed42/
```

以及对应归一化：

```text
RoboTwin/policy/pi0_ee_ten/assets/joint_pi0_ee_ten_lora/
├── robotwin_ten_pi0_ee_subset10_seed42/{norm_stats.json,provenance.json}
└── robotwin_ten_pi0_ee_subset50_seed42/{norm_stats.json,provenance.json}
```

还需要Pi0基础参数与tokenizer：

```text
transfer/openpi/openpi-assets/checkpoints/pi0_base/params/
transfer/openpi/big_vision/paligemma_tokenizer.model
```

Top-8簇数据放在私有ModelScope数据集：

```text
huahongyu/robotwin-k32-ten-top8-lora-data
```

下载并在仓库根目录解压：

```bash
python3 -m pip install -U modelscope-hub
ms-hub login

mkdir -p /workspace/modelscope_top8_lora
ms-hub download huahongyu/robotwin-k32-ten-top8-lora-data \
  --repo-type dataset \
  --local-dir /workspace/modelscope_top8_lora

cd /workspace/modelscope_top8_lora
sha256sum -c SHA256SUMS

cd /workspace/RoboLoRA
for archive in /workspace/modelscope_top8_lora/cluster_*.tar.zst; do
  tar --zstd -xf "$archive"
done
tar --zstd -xf /workspace/modelscope_top8_lora/top8_training_assets.tar.zst
```

解压后应得到8个簇数据集：

```bash
for cluster in 04 23 25 08 03 06 31 19; do
  test -f "data_clustering/data/cluster_exports/lambda003_calibrated5_k32_global/cluster_${cluster}_pi0_ee/meta/cluster_export.json"
done
```

数据包不包含Pi0基础权重、训练checkpoint、虚拟环境、仿真资源或十任务联合数据。

## 4. 训练前检查

```bash
cd /workspace/RoboLoRA
export OPENPI_DATA_HOME="$PWD/transfer/openpi"
export GPU_IDS=0,1,2,3
export FSDP_DEVICES=4
export PRETRAINED_PARAMS="$PWD/transfer/openpi/openpi-assets/checkpoints/pi0_base/params"

STAGE=prepare bash RoboTwin/policy/pi0_cluster_lora/run_ten_top8_b32.sh
STAGE=check bash RoboTwin/policy/pi0_cluster_lora/run_ten_top8_b32.sh
```

`prepare`会逐簇验证：完整50帧窗口、train/validation来源、起点采样索引、16维末端数据、32维归一化及配置中的20轮等价步数。

用簇25做两步smoke test：

```bash
bash RoboTwin/policy/pi0_cluster_lora/run.sh train \
  --config RoboTwin/policy/pi0_cluster_lora/config_ten_top8_b32.json \
  --run-name ten_top8_lora_b32_smoke \
  --clusters 25 --gpu 0,1,2,3 --batch-size 32 --fsdp-devices 4 \
  --train-steps 2 --save-interval 1 --keep-period 1 \
  --pretrained-params "$PRETRAINED_PARAMS"
```

## 5. 训练八个簇 LoRA

八个专家顺序训练，使用同一组GPU；不是八个任务同时抢占GPU。正式启动：

```bash
cd /workspace/RoboLoRA
nohup env \
  OPENPI_DATA_HOME="$PWD/transfer/openpi" \
  GPU_IDS=0,1,2,3 FSDP_DEVICES=4 \
  PRETRAINED_PARAMS="$PWD/transfer/openpi/openpi-assets/checkpoints/pi0_base/params" \
  STAGE=train \
  bash RoboTwin/policy/pi0_cluster_lora/run_ten_top8_b32.sh \
  > ten_top8_lorahub_e20_b32.log 2>&1 &
echo $!
```

查看日志：

```bash
tail -f ten_top8_lorahub_e20_b32.log
watch -n 2 nvidia-smi
```

完成标志：

```text
RoboTwin/policy/pi0_cluster_lora/runs/ten_top8_lorahub_e20_b32/training_summary.json
```

其中 `all_configured_clusters_complete` 必须为 `true`。中断后使用相同命令追加 `--resume`。

## 6. 构建专家Bank并检查Ours

专家完成后执行一次100条配置的prepare。它会从8个完整checkpoint提取便携LoRA模块，再按固定顺序构建约1.5GB的冻结Bank：

```bash
cd /workspace/RoboLoRA
DATASET_SIZE=100 STAGE=prepare \
GPU_IDS=0,1,2,3 FSDP_DEVICES=4 PRETRAINED_PARAMS="$PRETRAINED_PARAMS" \
bash RoboTwin/policy/pi0_cluster_router/run_ten_top8_b32_s10000.sh
```

预期生成：

```text
RoboTwin/policy/pi0_cluster_router/expert_bank/ten_top8_top3_lora_bank.npz
RoboTwin/policy/pi0_cluster_router/expert_bank/ten_top8_top3_lora_bank.json
```

第二次使用500条配置时直接复用并校验Bank，不会重复提取。

## 7. Ours-100训练

```bash
cd /workspace/RoboLoRA
nohup env \
  OPENPI_DATA_HOME="$PWD/transfer/openpi" \
  DATASET_SIZE=100 STAGE=train GPU_IDS=0,1,2,3 FSDP_DEVICES=4 \
  PRETRAINED_PARAMS="$PWD/transfer/openpi/openpi-assets/checkpoints/pi0_base/params" \
  bash RoboTwin/policy/pi0_cluster_router/run_ten_top8_b32_s10000.sh \
  > ours_ten_baseline100_b32_s10000.log 2>&1 &
echo $!
```

## 8. Ours-500训练

建议Ours-100结束后再启动，避免两个JAX任务争抢同一组GPU：

```bash
cd /workspace/RoboLoRA
nohup env \
  OPENPI_DATA_HOME="$PWD/transfer/openpi" \
  DATASET_SIZE=500 STAGE=train GPU_IDS=0,1,2,3 FSDP_DEVICES=4 \
  PRETRAINED_PARAMS="$PWD/transfer/openpi/openpi-assets/checkpoints/pi0_base/params" \
  bash RoboTwin/policy/pi0_cluster_router/run_ten_top8_b32_s10000.sh \
  > ours_ten_baseline500_b32_s10000.log 2>&1 &
echo $!
```

两个运行目录分别为：

```text
RoboTwin/policy/pi0_cluster_router/runs/cluster8_ten_top3_router_baseline100_b32_s10000/
RoboTwin/policy/pi0_cluster_router/runs/cluster8_ten_top3_router_baseline500_b32_s10000/
```

每个目录应包含 `2000 4000 6000 8000 10000` 五个检查点。续训时保持数据、batch、FSDP、步数和run-name不变，在命令末尾追加 `--resume`。

## 9. 评测入口

10,000步检查点每任务20次并保存视频：

```bash
DATASET_SIZE=100 STAGE=eval GPU_IDS=0 CHECKPOINT_STEP=10000 EVAL_EPISODES=20 \
bash RoboTwin/policy/pi0_cluster_router/run_ten_top8_b32_s10000.sh

DATASET_SIZE=500 STAGE=eval GPU_IDS=0 CHECKPOINT_STEP=10000 EVAL_EPISODES=20 \
bash RoboTwin/policy/pi0_cluster_router/run_ten_top8_b32_s10000.sh
```

当前Router评测入口使用RoboTwin原末端规划路径。若要与已完成baseline统一使用DLS，需要在Router评测入口单独接入同一DLS fixture后再做最终公平成功率/速度对比；训练本身不受该评测控制器选择影响。

## 10. 当前算法是否还需修改

本轮实验不建议再改Router结构。最关键的是控制变量：新Top-8顺序、十任务数据、batch 32、10,000步及正确归一化。代码层面本次只补齐必要兼容：

- 十任务列表由配置驱动；
- 100条与500条各用自己的联合数据和归一化；
- 新Top-8训练摘要与Bank顺序严格校验；
- 专家按20轮数据暴露训练，Ours按相同优化步数训练；
- 所有周期检查点显式保留。

完成主实验后，再根据Router的每任务/每层组Top-3频率、权重熵和专家负载决定是否调整Top-K或负载均衡系数。现在提前改结构会让新专家集合与旧实验难以归因。
