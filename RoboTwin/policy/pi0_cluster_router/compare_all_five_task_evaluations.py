#!/usr/bin/env python3
"""Summarize the four completed five-task, step-5000, seed-0 evaluations."""

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
TASKS = (
    "adjust_bottle", "click_alarmclock", "place_can_basket",
    "place_container_plate", "rotate_qrcode",
)
RUNS = {
    "pi0_baseline_b4": ROOT / "RoboTwin/policy/pi0_ee_five/runs/pi0_baseline100_b4_s5000",
    "ours_7cluster_b4": ROOT / "RoboTwin/policy/pi0_cluster_router/runs/cluster7_top3_router_b4_s5000",
    "ours_8cluster_vector_b4": ROOT / "RoboTwin/policy/pi0_cluster_router/runs/cluster8_vector_top3_router_baseline100_b4_s5000",
    "pi0_baseline_b32": ROOT / "RoboTwin/policy/pi0_ee_five/runs/pi0_baseline100_b32_s5000",
}


def wilson(successes, episodes, z=1.959963984540054):
    rate = successes / episodes
    denominator = 1 + z * z / episodes
    center = (rate + z * z / (2 * episodes)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / episodes + z * z / (4 * episodes**2)) / denominator
    return center - radius, center + radius


def load_result(run, task):
    folder = run / "evaluations" / task / "step_5000_seed_0_n20"
    result = json.loads((folder / "result.json").read_text())
    episodes = json.loads((folder / "episodes.json").read_text())
    if result["status"] != "complete" or result["episodes"] != 20 or len(episodes) != 20:
        raise ValueError(f"Incomplete evaluation: {folder}")
    if result["successes"] != sum(bool(item["success"]) for item in episodes):
        raise ValueError(f"Episode details disagree with result: {folder}")
    return result, episodes


def main():
    output = ROOT / "RoboTwin/policy/pi0_cluster_router/reports/five_task_evaluation_comparison"
    output.mkdir(parents=True, exist_ok=True)
    rows, summaries, seed_sets = [], {}, {}
    for run_name, run in RUNS.items():
        total_successes = total_episodes = 0
        seed_sets[run_name] = {}
        for task in TASKS:
            result, episodes = load_result(run, task)
            successes, count = result["successes"], result["episodes"]
            total_successes += successes
            total_episodes += count
            seed_sets[run_name][task] = {int(item["seed"]) for item in episodes}
            low, high = wilson(successes, count)
            rows.append({
                "experiment": run_name, "task": task,
                "successes": successes, "episodes": count,
                "success_rate": successes / count,
                "ci95_low": low, "ci95_high": high,
            })
        low, high = wilson(total_successes, total_episodes)
        summaries[run_name] = {
            "successes": total_successes,
            "episodes": total_episodes,
            "success_rate": total_successes / total_episodes,
            "ci95_wilson": [low, high],
        }

    baseline_b4 = summaries["pi0_baseline_b4"]["success_rate"]
    baseline_b32 = summaries["pi0_baseline_b32"]["success_rate"]
    for name, summary in summaries.items():
        summary["percentage_point_delta_vs_pi0_b4"] = 100 * (summary["success_rate"] - baseline_b4)
        summary["percentage_point_delta_vs_pi0_b32"] = 100 * (summary["success_rate"] - baseline_b32)

    common_seed_counts = {
        task: len(set.intersection(*(seed_sets[name][task] for name in RUNS)))
        for task in TASKS
    }
    report = {
        "protocol": "step 5000, eval seed 0, 20 completed episodes per task, five tasks",
        "experiments": summaries,
        "per_task": rows,
        "all_four_common_seed_counts": common_seed_counts,
        "statistical_note": (
            "Wilson intervals describe binomial uncertainty. Some tasks have different accepted episode seeds "
            "because native RoboTwin skips environments that its expert cannot solve, so this report does not "
            "claim a fully paired significance test."
        ),
    }
    (output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (output / "per_task.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    names = list(RUNS)
    lines = [
        "# 五任务评测结果对比", "",
        "统一口径：第 5,000 步、评测 seed 0、每任务 20 次、总计 100 次。成功率按五个任务全部 episode 汇总；由于每个任务样本数相同，宏平均和总成功率相等。", "",
        "| 实验 | Batch | 成功/总数 | 总成功率 | 95% Wilson CI | 相对 b4 基线 | 相对 b32 基线 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    batches = {"pi0_baseline_b4": 4, "ours_7cluster_b4": 4, "ours_8cluster_vector_b4": 4, "pi0_baseline_b32": 32}
    for name in names:
        value = summaries[name]
        lines.append(
            f"| `{name}` | {batches[name]} | {value['successes']}/{value['episodes']} | "
            f"{value['success_rate']:.1%} | [{value['ci95_wilson'][0]:.1%}, {value['ci95_wilson'][1]:.1%}] | "
            f"{value['percentage_point_delta_vs_pi0_b4']:+.1f} pp | "
            f"{value['percentage_point_delta_vs_pi0_b32']:+.1f} pp |"
        )
    lines += ["", "## 分任务", "", "| 任务 | Pi0 b4 | Ours旧7簇 b4 | Ours新8簇 b4 | Pi0 b32 |", "|---|---:|---:|---:|---:|"]
    lookup = {(row["experiment"], row["task"]): row for row in rows}
    for task in TASKS:
        cells = [f"{lookup[(name, task)]['successes']}/20 ({lookup[(name, task)]['success_rate']:.0%})" for name in names]
        lines.append(f"| `{task}` | " + " | ".join(cells) + " |")
    lines += [
        "", "## 解读", "",
        "- 当前最高的是 Pi0 b32：14/100（14%）。相对 Pi0 b4 提高 7 个百分点，说明在固定 5,000 个优化步时，更大的全局 batch 看到了更多样本，比较结果明显受 batch 影响。",
        "- 同为 batch 4 时，旧7簇 Ours 是 11%，比 Pi0 b4 高 4 个百分点；新8簇向量亲和度 Ours 是 8%，只高 1 个百分点。新检索方式更合理，但当前一次训练并没有转化成更高控制成功率。",
        "- 新8簇 Ours 在 `click_alarmclock` 和 `rotate_qrcode` 略有改善，在 `adjust_bottle`、`place_can_basket` 下降；这更像专家选择和路由训练的任务间权衡，而不是稳定的整体提升。",
        "- 每任务只有20次，一次成功就对应5个百分点；四组总体95%区间高度重叠。现阶段应把这些数值视为趋势，不能宣称统计显著优于。下一项公平实验必须把新8簇 Ours 也训练为全局 batch 32，其余数据、步数、学习率、warmup和评测协议保持一致。",
        "", "## 可比性限制", "",
        "RoboTwin会跳过专家策略无法求解的环境。四组在 `adjust_bottle` 和 `click_alarmclock` 的20个seed完全相同；其余任务有少量被接受seed不同，四组共同seed数分别记录在 `comparison.json`。因此这里只报告统一协议下的成功率与置信区间，不执行伪配对显著性检验。", "",
    ]
    (output / "analysis.md").write_text("\n".join(lines))
    print(output)


if __name__ == "__main__":
    main()
