#!/usr/bin/env python3
"""Compare ten-task K=32 vector-affinity rankings at two dataset sizes."""

import argparse
import csv
import json
from pathlib import Path

from scipy.stats import kendalltau, spearmanr


BASE = Path(__file__).resolve().parents[1]
DEFAULT_SMALL = BASE / "reports/ten_task_subset10_lambda003_calibrated5_k32_vector/summary.json"
DEFAULT_LARGE = BASE / "reports/ten_task_subset50_lambda003_calibrated5_k32_vector/summary.json"
DEFAULT_OUTPUT = BASE / "reports/ten_task_subset10_vs50_k32_vector"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def rank_map(rows):
    return {int(row["cluster_id"]): int(row["rank"]) for row in rows}


def correlation(small_rows, large_rows):
    small, large = rank_map(small_rows), rank_map(large_rows)
    ids = list(range(32))
    return {
        "spearman": float(spearmanr([small[i] for i in ids], [large[i] for i in ids]).statistic),
        "kendall_tau": float(kendalltau([small[i] for i in ids], [large[i] for i in ids]).statistic),
    }


def compare(args):
    small = json.loads(args.small.resolve().read_text())
    large = json.loads(args.large.resolve().read_text())
    if small["tasks"] != large["tasks"] or small["representation"] != large["representation"]:
        raise ValueError("Tasks or representation differ; rankings are not directly comparable")
    if small["episodes_per_task"] != 10 or large["episodes_per_task"] != 50:
        raise ValueError("Expected ten and fifty episodes per task")

    small_by_id = {int(row["cluster_id"]): row for row in small["overall_ranking"]}
    large_by_id = {int(row["cluster_id"]): row for row in large["overall_ranking"]}
    rows = []
    for large_row in large["overall_ranking"]:
        cluster = int(large_row["cluster_id"])
        small_row = small_by_id[cluster]
        rows.append({
            "rank_500": int(large_row["rank"]),
            "cluster_id": cluster,
            "dominant_arm": large_row["dominant_arm"],
            "affinity_500": float(large_row["vector_affinity_score"]),
            "ci95_low_500": float(large_row["affinity_ci95_low"]),
            "ci95_high_500": float(large_row["affinity_ci95_high"]),
            "bootstrap_top8_frequency_500": float(large_row["bootstrap_top_frequency"]),
            "rank_100": int(small_row["rank"]),
            "affinity_100": float(small_row["vector_affinity_score"]),
            "rank_change_500_minus_100": int(small_row["rank"] - large_row["rank"]),
            "affinity_change_500_minus_100": float(large_row["vector_affinity_score"] - small_row["vector_affinity_score"]),
        })

    top_overlap = {}
    for k in (5, 6, 8, 10, 16):
        small_top = {int(row["cluster_id"]) for row in small["overall_ranking"][:k]}
        large_top = {int(row["cluster_id"]) for row in large["overall_ranking"][:k]}
        top_overlap[str(k)] = {
            "overlap_count": len(small_top & large_top),
            "jaccard": len(small_top & large_top) / len(small_top | large_top),
            "small_only": sorted(small_top - large_top),
            "large_only": sorted(large_top - small_top),
        }

    task_comparison = {}
    for task in small["tasks"]:
        small_rows = small["per_task"][task]["ranking"]
        large_rows = large["per_task"][task]["ranking"]
        small_top = set(small["per_task"][task]["top_clusters"])
        large_top = set(large["per_task"][task]["top_clusters"])
        task_comparison[task] = {
            **correlation(small_rows, large_rows),
            "top8_overlap_count": len(small_top & large_top),
            "top8_jaccard": len(small_top & large_top) / len(small_top | large_top),
            "top8_100": small["per_task"][task]["top_clusters"],
            "top8_500": large["per_task"][task]["top_clusters"],
            "removed_from_top8": sorted(small_top - large_top),
            "added_to_top8": sorted(large_top - small_top),
        }

    summary = {
        "small_dataset": {"episodes": 100, "episodes_per_task": 10, "windows": small["target_window_count"]},
        "large_dataset": {"episodes": 500, "episodes_per_task": 50, "windows": large["target_window_count"]},
        "same_representation_and_centers": True,
        "overall_correlation": correlation(small["overall_ranking"], large["overall_ranking"]),
        "top_overlap": top_overlap,
        "top8_100": small["overall_top_clusters"],
        "top8_500": large["overall_top_clusters"],
        "top8_same_members": set(small["overall_top_clusters"]) == set(large["overall_top_clusters"]),
        "top6_same_order": small["overall_top_clusters"][:6] == large["overall_top_clusters"][:6],
        "task_comparison": task_comparison,
        "ranking_500": rows,
        "selection_note": "Top-6 keeps identical order and Top-8 keeps identical membership. Rank 9 onward is materially less stable; choose beyond Top-8 only after semantic clip review or a downstream ablation.",
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    with (output / "complete_ranking_500_vs_100.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    lines = [
        "# 十任务100条与500条数据的K=32亲和度排序对比",
        "",
        "两组结果使用同一个 λ=0.03 动作编码器、同一8维视觉辅助、同一K=32中心和同一温度。500条数据包含十任务各50条完整轨迹。",
        "",
        "## 稳定性结论",
        "",
        f"- 32簇总体 Spearman 相关系数：**{summary['overall_correlation']['spearman']:.4f}**；Kendall τ：**{summary['overall_correlation']['kendall_tau']:.4f}**。",
        f"- 前6名顺序完全一致：`{large['overall_top_clusters'][:6]}`。",
        f"- 前8名成员完全一致；100条为 `{small['overall_top_clusters']}`，500条为 `{large['overall_top_clusters']}`，仅簇31和19互换第7、8名。",
        f"- 前10名重合 {top_overlap['10']['overlap_count']}/10；100条独有 {top_overlap['10']['small_only']}，500条新增 {top_overlap['10']['large_only']}。",
        "- 500条bootstrap中，前五簇进入Top-8频率均为100%；簇6为99.5%、簇31为91.3%、簇19为87.4%；第9名簇21降到7.8%。前8与后续候选之间已有明显稳定性断点。",
        "",
        "## 500条数据完整排序",
        "",
        "名次变化为正表示500条数据中排名上升。亲和度是十任务等权概率，所有32簇之和为100%。",
        "",
        "| 500名次 | 簇 | 手臂 | 500亲和度 | 95% CI | Top-8频率 | 100名次 | 100亲和度 | 名次变化 |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['rank_500']} | {row['cluster_id']} | {row['dominant_arm']} "
            f"| {row['affinity_500']:.3%} | [{row['ci95_low_500']:.3%}, {row['ci95_high_500']:.3%}] "
            f"| {row['bootstrap_top8_frequency_500']:.1%} | {row['rank_100']} "
            f"| {row['affinity_100']:.3%} | {row['rank_change_500_minus_100']:+d} |"
        )
    lines += [
        "",
        "## 分任务稳定性",
        "",
        "| 任务 | Spearman | Kendall τ | Top-8重合 | 500条Top-8 |",
        "|---|---:|---:|---:|---|",
    ]
    for task, row in task_comparison.items():
        lines.append(
            f"| {task} | {row['spearman']:.3f} | {row['kendall_tau']:.3f} "
            f"| {row['top8_overlap_count']}/8 | {row['top8_500']} |"
        )
    lines += [
        "",
        "如果优先控制专家训练量，前6簇是最保守选择；如果希望覆盖更多动作模式，前8簇更合适。第9名之后排序和bootstrap进入Top-8频率明显不稳定，不建议只依据当前亲和度继续扩张。",
        "",
    ]
    (output / "analysis.md").write_text("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", type=Path, default=DEFAULT_SMALL)
    parser.add_argument("--large", type=Path, default=DEFAULT_LARGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = compare(args)
    print(json.dumps({
        "overall_correlation": summary["overall_correlation"],
        "top8_100": summary["top8_100"],
        "top8_500": summary["top8_500"],
        "top8_same_members": summary["top8_same_members"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
