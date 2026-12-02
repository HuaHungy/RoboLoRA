#!/usr/bin/env python3
"""Rank the selected K=32 centers for each task in the ten-task subset.

This reuses the frozen lambda=.03 / calibrated-5% representation and K-means
centers.  It never refits on target tasks.  Scores are soft affinities averaged
within complete episodes and then equally over episodes; the overall score also
weights all ten tasks equally.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[1]
DEFAULT_RUN = BASE / "runs/mlp_temporal_20261109_230731_563725"
DEFAULT_DATASET = BASE / "data/merged/robotwin_ten_pi0_ee_subset10_seed42"
DEFAULT_AUDIT = BASE / "reports/k32_lambda003_calibrated5_arm_symmetry_audit/summary.json"
DEFAULT_OUTPUT = BASE / "reports/ten_task_subset10_lambda003_calibrated5_k32_vector"
VARIANT = "lambda0_03__calibrated5"


def json_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def squared_distances(vectors, centers):
    return np.square(vectors[:, None] - centers[None]).sum(axis=-1)


def calibrated_temperature(distance2, train_ids, target_odds):
    nearest = np.partition(distance2[train_ids], 1, axis=1)[:, :2]
    nearest.sort(axis=1)
    median_margin = float(np.median(nearest[:, 1] - nearest[:, 0]))
    if median_margin <= 1e-12 or target_odds <= 1:
        raise ValueError("Degenerate temperature calibration")
    return median_margin / np.log(target_odds), median_margin


def soft_affinity(distance2, temperature):
    logits = -(distance2 - distance2.min(axis=1, keepdims=True)) / temperature
    values = np.exp(logits)
    values /= values.sum(axis=1, keepdims=True)
    return values


def match_subset(index, dataset):
    mapping = json_rows(dataset / "meta/source_episodes.jsonl")
    subset_summary = json.loads((dataset / "meta/subset_summary.json").read_text())
    tasks = tuple(subset_summary["tasks"])
    lookup = {(row["task"], int(row["source_episode_index"])): row for row in mapping}
    if len(mapping) != len(lookup) or set(row["task"] for row in mapping) != set(tasks):
        raise ValueError("Invalid or incomplete subset source mapping")
    subset_rows, starts = [], defaultdict(list)
    for embedding_row, row in enumerate(index):
        key = (row["dataset_id"], int(row["lerobot_episode_index"]))
        target = lookup.get(key)
        if target is None:
            continue
        if Path(row["source_path"]).resolve() != Path(target["source_parquet"]).resolve():
            raise ValueError("Clustering and merged-dataset provenance disagree")
        starts[key].append(int(row["start"]))
        subset_rows.append({
            **row,
            "embedding_row": embedding_row,
            "subset_episode_index": int(target["episode_index"]),
            "subset_parquet": str(dataset / target["merged_parquet"]),
        })
    for key, target in lookup.items():
        expected = list(range(0, int(target["length"]) - 50 + 1, 25))
        if sorted(starts[key]) != expected:
            raise ValueError(f"Missing or duplicate clustering windows for {key}")
    return tasks, subset_rows, subset_summary


def episode_and_task_scores(values, subset_rows, tasks):
    grouped = {task: defaultdict(list) for task in tasks}
    for row in subset_rows:
        grouped[row["dataset_id"]][int(row["subset_episode_index"])].append(int(row["embedding_row"]))
    episodes, task_scores = {}, []
    for task in tasks:
        episodes[task] = np.stack([
            values[indices].mean(axis=0) for _, indices in sorted(grouped[task].items())
        ])
        task_scores.append(episodes[task].mean(axis=0))
    return np.mean(task_scores, axis=0), np.stack(task_scores), episodes


def bootstrap(episodes, tasks, repeats, seed, top_k):
    rng = np.random.default_rng(seed)
    samples = np.empty((repeats, 32), dtype=np.float32)
    frequency = np.zeros(32, dtype=np.int64)
    for repeat in range(repeats):
        per_task = []
        for task in tasks:
            values = episodes[task]
            per_task.append(values[rng.integers(len(values), size=len(values))].mean(axis=0))
        samples[repeat] = np.mean(per_task, axis=0)
        frequency[np.argsort(-samples[repeat], kind="stable")[:top_k]] += 1
    return samples, frequency / repeats


def rank(args):
    run, dataset = args.run.resolve(), args.dataset.resolve()
    variant, folder = run / "evaluation" / VARIANT, run / "evaluation" / VARIANT / "k32"
    z, centers, labels = np.load(variant / "z.npy"), np.load(folder / "centers.npy"), np.load(folder / "labels.npy")
    index = json_rows(run / "index.jsonl")
    if len(index) != len(z) or labels.shape != (len(z),) or centers.shape != (32, z.shape[1]):
        raise ValueError("Embedding, label, center, and index dimensions disagree")
    distance2 = squared_distances(z, centers)
    np.testing.assert_array_equal(labels, distance2.argmin(axis=1))
    tasks, subset_rows, subset_summary = match_subset(index, dataset)
    train_ids = np.asarray([i for i, row in enumerate(index) if row["split"] == "train"])
    temperature, median_margin = calibrated_temperature(distance2, train_ids, args.target_odds)
    affinities = soft_affinity(distance2, temperature)
    overall, task_scores, episodes = episode_and_task_scores(affinities, subset_rows, tasks)
    center_unit = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    overall_cosine, task_cosine, _ = episode_and_task_scores(z @ center_unit.T, subset_rows, tasks)
    boot, frequency = bootstrap(episodes, tasks, args.bootstrap_repeats, args.seed, args.top_k)
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
    audit = json.loads(args.arm_audit.resolve().read_text())
    review = {int(row["cluster_id"]): row for row in audit["clusters"]}

    overall_order = np.argsort(-overall, kind="stable")
    per_task_orders = {task: np.argsort(-task_scores[i], kind="stable") for i, task in enumerate(tasks)}
    ranking = []
    for position, cluster in enumerate(overall_order, 1):
        cluster = int(cluster)
        ranking.append({
            "rank": position,
            "cluster_id": cluster,
            "dominant_arm": review[cluster]["dominant_arm"]["majority"],
            "dominant_arm_fraction": float(review[cluster]["dominant_arm"]["majority_fraction"]),
            "gripper_event": review[cluster]["gripper_event"]["majority"],
            "vector_affinity_score": float(overall[cluster]),
            "affinity_ci95_low": float(lower[cluster]),
            "affinity_ci95_high": float(upper[cluster]),
            "bootstrap_top_frequency": float(frequency[cluster]),
            "mean_cosine_similarity": float(overall_cosine[cluster]),
            **{f"{task}_affinity": float(task_scores[i, cluster]) for i, task in enumerate(tasks)},
            **{f"{task}_rank": int(np.flatnonzero(per_task_orders[task] == cluster)[0] + 1) for task in tasks},
        })

    per_task = {}
    task_csv_rows = []
    for task_index, task in enumerate(tasks):
        ordered = []
        for position, cluster in enumerate(per_task_orders[task], 1):
            cluster = int(cluster)
            row = {
                "task": task,
                "rank": position,
                "cluster_id": cluster,
                "dominant_arm": review[cluster]["dominant_arm"]["majority"],
                "dominant_arm_fraction": float(review[cluster]["dominant_arm"]["majority_fraction"]),
                "gripper_event": review[cluster]["gripper_event"]["majority"],
                "vector_affinity_score": float(task_scores[task_index, cluster]),
                "mean_cosine_similarity": float(task_cosine[task_index, cluster]),
            }
            ordered.append(row)
            task_csv_rows.append(row)
        per_task[task] = {
            "episode_count": int(len(episodes[task])),
            "window_count": int(sum(row["dataset_id"] == task for row in subset_rows)),
            "top_clusters": [int(x) for x in per_task_orders[task][:args.top_k]],
            "ranking": ordered,
        }

    summary = {
        "method": "task/episode-balanced soft latent affinity to the existing K=32 centers",
        "representation": {
            "variant": VARIANT,
            "dimensions": int(z.shape[1]),
            "motion_dimensions": 64,
            "visual_dimensions": 8,
            "visual_alpha": json.loads((variant / "visual_distance.json").read_text())["validation"]["alpha"],
        },
        "dataset": str(dataset),
        "tasks": list(tasks),
        "episodes_per_task": subset_summary["episodes_per_task"],
        "target_window_count": len(subset_rows),
        "weighting": "windows mean within episode; episodes equal within task; tasks equal overall",
        "temperature_calibration": {
            "split": "original clustering train only",
            "target_nearest_vs_second_odds": args.target_odds,
            "median_nearest_second_distance2_margin": median_margin,
            "temperature": float(temperature),
        },
        "overall_top_clusters": [int(x) for x in overall_order[:args.top_k]],
        "overall_ranking": ranking,
        "per_task": per_task,
        "bootstrap": {"repeats": args.bootstrap_repeats, "seed": args.seed, "unit": "whole episodes within each task"},
        "arm_symmetry_decision": {
            "requested_32_to_16_collapse_applied": False,
            "reason": audit["conclusion"],
            "audit_results": audit["results"],
            "audit_report": str(args.arm_audit.resolve()),
        },
        "caveat": "Affinity is latent-space retrieval, not semantic ground truth or downstream success rate.",
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    write_rows(output / "subset_windows.jsonl", subset_rows)
    with (output / "cluster_ranking.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ranking[0]))
        writer.writeheader(); writer.writerows(ranking)
    with (output / "per_task_cluster_ranking.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(task_csv_rows[0]))
        writer.writeheader(); writer.writerows(task_csv_rows)

    lines = [
        "# 十任务 K=32 潜在向量亲和度排序",
        "",
        "## 左右手合并判定",
        "",
        "现有 K=32 **没有合并成 16 类**。原模型保留左右通道顺序，且交换审计发现"
        f"左手 {audit['dominant_arm_cluster_counts'].get('left', 0)} 簇、"
        f"右手 {audit['dominant_arm_cluster_counts'].get('right', 0)} 簇、"
        f"双臂 {audit['dominant_arm_cluster_counts'].get('both', 0)} 簇；"
        "交换映射不是完整双射，也包含自映射与非互易关系。强行两两合并会混合不同夹爪阶段和双臂协同行为。",
        "",
        "因此本报告先保留 32 个真实簇，并明确标注每簇的主运动手。若要 16 个左右手无关类，需要重新训练交换不变表示并重新做 K=16。",
        "",
        "## 十任务总体排序",
        "",
        f"数据为十任务各 {subset_summary['episodes_per_task']} 条完整轨迹。窗口先在轨迹内等权平均，再在任务内、十任务间等权平均。温度 T={temperature:.6f}，只由原聚类训练划分校准。",
        "",
        "| 名次 | 簇 | 主运动手 | 夹爪模式 | 亲和度 | 95% CI | Top-8频率 |",
        "|---:|---:|---|---|---:|---:|---:|",
    ]
    for row in ranking[:args.top_k]:
        lines.append(
            f"| {row['rank']} | {row['cluster_id']} | {row['dominant_arm']} ({row['dominant_arm_fraction']:.0%}) "
            f"| {row['gripper_event']} | {row['vector_affinity_score']:.3%} "
            f"| [{row['affinity_ci95_low']:.3%}, {row['affinity_ci95_high']:.3%}] "
            f"| {row['bootstrap_top_frequency']:.1%} |"
        )
    lines += ["", "## 分任务 Top-8", "", "| 任务 | Top-8 簇（从高到低） |", "|---|---|"]
    for task in tasks:
        decorated = []
        for cluster in per_task[task]["top_clusters"]:
            arm = review[cluster]["dominant_arm"]["majority"]
            decorated.append(f"{cluster}({arm})")
        lines.append(f"| {task} | {', '.join(decorated)} |")
    lines += [
        "",
        "完整 32 簇分任务排序见 `per_task_cluster_ranking.csv`；总体排序见 `cluster_ranking.csv`；目标窗口映射见 `subset_windows.jsonl`。",
        "",
    ]
    (output / "analysis.md").write_text("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--arm-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--target-odds", type=float, default=9.0)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    if args.top_k <= 0 or args.bootstrap_repeats <= 0:
        parser.error("top-k and bootstrap-repeats must be positive")
    summary = rank(args)
    print(json.dumps({
        "overall_top_clusters": summary["overall_top_clusters"],
        "per_task_top_clusters": {task: row["top_clusters"] for task, row in summary["per_task"].items()},
        "arm_collapse_applied": summary["arm_symmetry_decision"]["requested_32_to_16_collapse_applied"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
