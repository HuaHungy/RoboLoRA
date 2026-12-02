"""Evaluate all ten Pi0 tasks with DLS on the baseline's fixed episodes."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import traceback

from common import HERE, TASKS, write_json
from pipeline import invoke


def result_dir(run_dir: Path, task: str, step: int, seed: int, episodes: int, suffix: str = "") -> Path:
    return run_dir / "evaluations" / task / f"step_{step}_seed_{seed}_n{episodes}{suffix}"


def comparison_row(task: str, baseline_path: Path, dls_path: Path) -> dict:
    baseline = json.loads(baseline_path.read_text())
    dls = json.loads(dls_path.read_text())
    baseline_planning = baseline.get("timing", {}).get("ee_planning", {})
    dls_planning = dls.get("timing", {}).get("ee_planning", {})
    base_seconds = baseline_planning.get("mean_planning_wall_seconds")
    dls_seconds = dls_planning.get("mean_planning_wall_seconds")
    videos = sorted(dls_path.parent.glob("episode*.mp4"))
    return {
        "task": task,
        "status": "complete",
        "baseline_successes": int(baseline["successes"]),
        "dls_successes": int(dls["successes"]),
        "episodes": int(dls["episodes"]),
        "baseline_success_rate": float(baseline["success_rate"]),
        "dls_success_rate": float(dls["success_rate"]),
        "success_rate_delta": float(dls["success_rate"] - baseline["success_rate"]),
        "baseline_planning_seconds_per_action": base_seconds,
        "dls_planning_seconds_per_action": dls_seconds,
        "planning_speedup": (base_seconds / dls_seconds if base_seconds and dls_seconds else None),
        "fast_ik_success_rate": dls_planning.get("fast_ik_success_rate"),
        "motiongen_fallback_rate": dls_planning.get("motiongen_fallback_rate"),
        "dls_elapsed_seconds": float(dls["elapsed_seconds"]),
        "dls_total_actions": int(dls["total_actions"]),
        "video_count": len(videos),
        "video_bytes": sum(path.stat().st_size for path in videos),
        "baseline_result": str(baseline_path),
        "dls_result": str(dls_path),
    }


def fmt(value, pattern: str, missing: str = "-") -> str:
    return missing if value is None else format(value, pattern)


def write_report(output_dir: Path, rows: list[dict], args: argparse.Namespace) -> None:
    complete = [row for row in rows if row["status"] == "complete"]
    payload = {
        "updated_at": datetime.now().isoformat(),
        "checkpoint_step": args.checkpoint_step,
        "episodes_per_task": args.episodes,
        "seed": args.seed,
        "video_enabled": not args.no_video,
        "tasks_complete": len(complete),
        "tasks_total": len(TASKS),
        "rows": rows,
    }
    if complete:
        payload["aggregate"] = {
            "baseline_successes": sum(row["baseline_successes"] for row in complete),
            "dls_successes": sum(row["dls_successes"] for row in complete),
            "episodes": sum(row["episodes"] for row in complete),
            "baseline_success_rate": (
                sum(row["baseline_successes"] for row in complete) / sum(row["episodes"] for row in complete)
            ),
            "dls_success_rate": (
                sum(row["dls_successes"] for row in complete) / sum(row["episodes"] for row in complete)
            ),
            "dls_elapsed_seconds": sum(row["dls_elapsed_seconds"] for row in complete),
        }
    write_json(output_dir / "summary.json", payload)

    lines = [
        f"# 十任务 DLS 评测：checkpoint {args.checkpoint_step}", "",
        f"每个任务回放baseline保存的{args.episodes}组固定种子与指令。"
        f"视频：{'开启' if not args.no_video else '关闭'}。", "",
        "| 任务 | 状态 | Baseline | DLS | 差值 | Baseline规划(s) | DLS规划(s) | 规划加速 | 回退率 | 用时 | 视频 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_task = {row["task"]: row for row in rows}
    for task in TASKS:
        row = by_task.get(task)
        if row is None:
            lines.append(f"| `{task}` | pending | - | - | - | - | - | - | - | - | - |")
        elif row["status"] != "complete":
            lines.append(f"| `{task}` | failed | - | - | - | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| `{task}` | complete | {row['baseline_successes']}/{row['episodes']} "
                f"({row['baseline_success_rate']:.0%}) | {row['dls_successes']}/{row['episodes']} "
                f"({row['dls_success_rate']:.0%}) | {row['success_rate_delta']:+.0%} | "
                f"{fmt(row['baseline_planning_seconds_per_action'], '.4f')} | "
                f"{fmt(row['dls_planning_seconds_per_action'], '.4f')} | "
                f"{fmt(row['planning_speedup'], '.2f')}x | "
                f"{fmt(row['motiongen_fallback_rate'], '.2%')} | "
                f"{row['dls_elapsed_seconds'] / 60:.1f} min | {row['video_count']} |"
            )
    aggregate = payload.get("aggregate")
    if aggregate:
        lines += ["", (
            f"当前已完成 **{len(complete)}/{len(TASKS)}** 个任务；累计baseline "
            f"**{aggregate['baseline_successes']}/{aggregate['episodes']} "
            f"({aggregate['baseline_success_rate']:.1%})**，DLS "
            f"**{aggregate['dls_successes']}/{aggregate['episodes']} "
            f"({aggregate['dls_success_rate']:.1%})**。"
        )]
    failed = [row for row in rows if row["status"] == "failed"]
    if failed:
        lines += ["", "## 失败项", ""]
        lines.extend(f"- `{row['task']}`: `{row['reason']}`" for row in failed)
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=HERE / "runs/pi0_ten_baseline100_b32_s20000")
    parser.add_argument("--checkpoint-step", type=int, default=15000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    output_dir = (args.output_dir or (
        args.run_dir / "ik_algorithm_benchmarks" /
        f"ten_tasks_dls_step{args.checkpoint_step}_n{args.episodes}"
    )).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["ROBOTWIN_IK_FALLBACK"] = "1"
    os.environ["ROBOTWIN_PARALLEL_EE_PLANNING"] = "0"
    os.environ["ROBOTWIN_CUROBO_USE_CUDA_GRAPH"] = "0"

    rows: list[dict] = []
    write_report(output_dir, rows, args)
    for task in TASKS:
        baseline_dir = result_dir(args.run_dir, task, args.checkpoint_step, args.seed, args.episodes)
        baseline_path = baseline_dir / "result.json"
        fixtures = baseline_dir / "episodes.json"
        dls_dir = result_dir(args.run_dir, task, args.checkpoint_step, args.seed, args.episodes, "_ikalg_dls")
        dls_path = dls_dir / "result.json"
        try:
            if not baseline_path.is_file() or not fixtures.is_file():
                raise FileNotFoundError(f"Missing baseline result or episode fixtures: {baseline_dir}")
            if not dls_path.is_file():
                command = [
                    "--task", task, "--run-dir", str(args.run_dir),
                    "--episodes", str(args.episodes), "--seed", str(args.seed),
                    "--checkpoint-step", str(args.checkpoint_step),
                    "--output-tag", "ikalg_dls", "--fixed-episodes", str(fixtures),
                    "--restart-incomplete",
                ]
                if args.no_video:
                    command.append("--no-video")
                else:
                    command.append("--allow-fixed-video")
                invoke("evaluate.py", command, output_dir / "logs", evaluation=True)
            row = comparison_row(task, baseline_path, dls_path)
        except BaseException as error:
            row = {
                "task": task,
                "status": "failed",
                "reason": repr(error),
                "traceback": traceback.format_exc(),
            }
        rows.append(row)
        write_report(output_dir, rows, args)
        print(f"[{task}] {row['status']} ({len(rows)}/{len(TASKS)}); report={output_dir / 'report.md'}", flush=True)

    print(f"All ten tasks processed: {output_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
