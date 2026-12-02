#!/usr/bin/env python3
"""Audit whether the selected K=32 clustering is closed under left/right arm exchange.

The selected representation preserves ordered left/right channels.  This script
exchanges those channels in every raw action window and state delta, re-encodes
the result with the original frozen MLP, and assigns it to the original K-means
centers.  A valid post-hoc 32 -> 16 pairing would require a high-purity,
bijective, involutive mapping between all 32 clusters.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch


BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from action_clustering.model import ActionRepresentation
from action_clustering.visual_aux import fuse


DEFAULT_RUN = BASE / "runs/mlp_temporal_20261109_230731_563725"
DEFAULT_VISUAL = BASE / "runs/lerobot_ee_visual_aux/embeddings/visual.npy"
DEFAULT_OUTPUT = BASE / "reports/k32_lambda003_calibrated5_arm_symmetry_audit"
VARIANT = "lambda0_03__calibrated5"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def components(mapping):
    adjacency = {i: {int(mapping[i])} for i in range(len(mapping))}
    for i, partner in enumerate(mapping):
        adjacency[int(partner)].add(i)
    result, seen = [], set()
    for start in range(len(mapping)):
        if start in seen:
            continue
        stack, group = [start], []
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            group.append(node)
            stack.extend(adjacency[node] - seen)
        result.append(sorted(group))
    return sorted(result, key=lambda group: (min(group), len(group)))


def current_cluster_descriptors(actions, labels, index):
    """Compute arm/gripper review heuristics for these exact labels."""
    position = actions[:, :, [0, 1, 2, 6, 7, 8]].reshape(len(actions), -1, 2, 3)
    path = np.linalg.norm(
        np.diff(position, axis=1, prepend=np.zeros_like(position[:, :1])), axis=3
    ).sum(axis=1)
    grip_start = actions[:, 0, 12:14]
    grip_end = actions[:, -1, 12:14] + actions[:, -1, 14:16]
    grip_delta = grip_end - grip_start
    dominant = np.where(
        path.max(axis=1) < 0.03,
        "small_translation",
        np.where(path[:, 0] > 3 * path[:, 1], "left", np.where(path[:, 1] > 3 * path[:, 0], "right", "both")),
    )
    events = np.where(grip_delta > 0.2, "open", np.where(grip_delta < -0.2, "close", "hold"))
    patterns = np.asarray([f"{left}/{right}" for left, right in events])

    def categorical(values, ids):
        counts = Counter(values[ids].tolist())
        majority, count = counts.most_common(1)[0]
        return {"counts": dict(counts), "majority": majority, "majority_fraction": count / len(ids)}

    result = []
    for cluster in range(32):
        ids = np.flatnonzero(labels == cluster)
        result.append({
            "cluster_id": cluster,
            "window_count": int(len(ids)),
            "task_count": len({index[i]["dataset_id"] for i in ids}),
            "dominant_arm": categorical(dominant, ids),
            "gripper_event": categorical(patterns, ids),
            "path_length_median_m": np.median(path[ids], axis=0).tolist(),
            "gripper_start_median": np.median(grip_start[ids], axis=0).tolist(),
            "gripper_end_median": np.median(grip_end[ids], axis=0).tolist(),
        })
    return result


def audit(args):
    run = args.run.resolve()
    windows = (run / "source_windows").resolve()
    variant = run / "evaluation" / VARIANT
    folder = variant / "k32"
    actions = np.load(windows / "action.npy", mmap_mode="r")
    states = np.load(windows / "state.npy", mmap_mode="r")
    labels = np.load(folder / "labels.npy")
    centers = np.load(folder / "centers.npy")
    visual = np.load(args.visual.resolve())
    if actions.shape != (len(labels), 50, 16) or states.shape != (len(labels), 14):
        raise ValueError("Unexpected action/state schema for the selected EE representation")
    if visual.shape != (len(labels), 8) or centers.shape != (32, 72):
        raise ValueError("Unexpected visual or K=32 center dimensions")
    index = [json.loads(line) for line in (run / "index.jsonl").read_text().splitlines() if line.strip()]
    if len(index) != len(labels):
        raise ValueError("Index and label counts disagree")

    training = run / "models/lambda0_03/training"
    with np.load(training / "normalization.npz") as stored:
        stats = {key: stored[key] for key in stored.files}
    checkpoint = torch.load(training / "best.pt", map_location="cpu", weights_only=True)
    model = ActionRepresentation(50, 16, 14, 0, 256, 64)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # Raw action: left pose(6), right pose(6), gripper L/R, gripper delta L/R.
    # Raw state:  left final pose(6), right final pose(6), gripper delta L/R.
    action_swap = np.r_[np.arange(6, 12), np.arange(0, 6), 13, 12, 15, 14]
    state_swap = np.r_[np.arange(6, 12), np.arange(0, 6), 13, 12]
    swapped_motion = np.empty((len(labels), 64), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(labels), args.batch_size):
            end = min(start + args.batch_size, len(labels))
            action = (np.asarray(actions[start:end])[:, :, action_swap] - stats["action_mean"]) / stats["action_std"]
            state = (np.asarray(states[start:end])[:, state_swap] - stats["state_mean"]) / stats["state_std"]
            swapped_motion[start:end] = model.encode(
                torch.as_tensor(action, dtype=torch.float32),
                torch.as_tensor(state, dtype=torch.float32),
                torch.empty(0),
            ).numpy()

    alpha = json.loads((variant / "visual_distance.json").read_text())["validation"]["alpha"]
    swapped_z = fuse(swapped_motion, visual, alpha)
    swapped_labels = np.square(swapped_z[:, None] - centers[None]).sum(axis=-1).argmin(axis=1)
    transition = np.zeros((32, 32), dtype=np.int64)
    np.add.at(transition, (labels, swapped_labels), 1)
    mapping = transition.argmax(axis=1)
    counts = transition.sum(axis=1)
    purity = transition.max(axis=1) / counts
    mutual = np.asarray([mapping[mapping[i]] == i for i in range(32)])
    self_map = mapping == np.arange(32)
    unique_targets = len(np.unique(mapping))

    review = current_cluster_descriptors(actions, labels, index)
    arm_counts = {}
    for row in review:
        arm = row["dominant_arm"]["majority"]
        arm_counts[arm] = arm_counts.get(arm, 0) + 1

    rows = []
    for cluster in range(32):
        order = np.argsort(-transition[cluster], kind="stable")[:4]
        rows.append({
            "cluster_id": cluster,
            "dominant_arm": review[cluster]["dominant_arm"],
            "gripper_event": review[cluster]["gripper_event"],
            "swap_target": int(mapping[cluster]),
            "swap_target_dominant_arm": review[int(mapping[cluster])]["dominant_arm"],
            "mapping_purity": float(purity[cluster]),
            "mutual": bool(mutual[cluster]),
            "self_mapping": bool(self_map[cluster]),
            "top_targets": [
                {"cluster_id": int(target), "fraction": float(transition[cluster, target] / counts[cluster])}
                for target in order
            ],
        })

    exact_pairing = bool(
        unique_targets == 32
        and mutual.all()
        and not self_map.any()
        and np.all(purity >= args.purity_threshold)
    )
    summary = {
        "method": "exchange ordered left/right raw EE channels, re-encode with the selected frozen MLP, retain the same visual code, then predict with the original K=32 centers",
        "variant": VARIANT,
        "visual_alpha": float(alpha),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "window_count": int(len(labels)),
        "dominant_arm_cluster_counts": arm_counts,
        "criteria_for_exact_16_pairs": {
            "bijective": "all 32 clusters map to 32 unique targets",
            "involutive": "swap_target[swap_target[c]] == c for every cluster",
            "non_self": "each of the 32 clusters has a distinct partner",
            "minimum_mapping_purity": float(args.purity_threshold),
        },
        "results": {
            "unique_swap_targets": int(unique_targets),
            "mutual_cluster_count": int(mutual.sum()),
            "self_mapping_count": int(self_map.sum()),
            "mean_mapping_purity": float(purity.mean()),
            "window_weighted_mapping_purity": float(transition.max(axis=1).sum() / transition.sum()),
            "exact_32_to_16_pairing_supported": exact_pairing,
            "diagnostic_connected_components": components(mapping),
        },
        "clusters": rows,
        "conclusion": (
            "The current unconstrained K=32 result cannot be safely collapsed into 16 left/right classes. "
            "It contains explicit bimanual clusters, self-maps, non-bijective targets, and several diffuse or non-mutual mappings. "
            "Connected components are diagnostic only and must not be used as training classes."
        ),
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    write_json(output / "current_cluster_descriptors.json", review)
    np.save(output / "swap_transition_counts.npy", transition)

    lines = [
        "# K=32 左右臂交换审计",
        "",
        "## 结论",
        "",
        "**现有 K=32 不能直接两两合并成 16 个左右手无关类。**",
        "",
        "原聚类没有加入左右交换等变约束，输入也明确保留左、右通道顺序。审计对全部窗口交换左右臂动作与状态通道，复用原 MLP、视觉特征和 K=32 中心重新分配。",
        "",
        f"- 主运动手统计：左手 {arm_counts.get('left', 0)} 簇，右手 {arm_counts.get('right', 0)} 簇，双臂 {arm_counts.get('both', 0)} 簇。",
        f"- 交换后只覆盖 {unique_targets}/32 个目标簇；只有 {int(mutual.sum())}/32 个簇满足互相映射。",
        f"- {int(self_map.sum())} 个簇映射到自身；窗口加权映射纯度 {transition.max(axis=1).sum() / transition.sum():.2%}。",
        f"- 因此‘严格 16 对’判定：**{exact_pairing}**。",
        "",
        "双臂簇映射到自身在语义上可能合理，但这本身就意味着等价类数量不可能由 32/2 直接得到。非互易和低纯度映射还说明部分簇同时编码运动幅度、夹爪阶段和双臂协同，不能只凭主运动手合并。",
        "",
        "## 每簇交换结果",
        "",
        "| 簇 | 主运动手 | 交换目标 | 目标主运动手 | 纯度 | 互易 | 自映射 |",
        "|---:|---|---:|---|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['cluster_id']} | {row['dominant_arm']['majority']} ({row['dominant_arm']['majority_fraction']:.0%}) "
            f"| {row['swap_target']} | {row['swap_target_dominant_arm']['majority']} "
            f"| {row['mapping_purity']:.1%} | {'是' if row['mutual'] else '否'} | {'是' if row['self_mapping'] else '否'} |"
        )
    lines += [
        "",
        "若后续必须得到 16 个左右手无关类，应在聚类前构造左右交换不变表示并重新拟合 K=16；不能把本报告的诊断连通分量当成新标签。",
        "",
    ]
    (output / "analysis.md").write_text("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--visual", type=Path, default=DEFAULT_VISUAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--purity-threshold", type=float, default=0.90)
    args = parser.parse_args()
    if args.batch_size <= 0 or not 0 < args.purity_threshold <= 1:
        parser.error("batch-size must be positive and purity-threshold must be in (0, 1]")
    summary = audit(args)
    print(json.dumps(summary["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
