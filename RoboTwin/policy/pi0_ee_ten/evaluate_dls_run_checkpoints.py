"""Evaluate arbitrary checkpoints from one run with DLS on shared fixtures."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import traceback

from common import HERE, TASKS, write_json
from pipeline import invoke


def evaluation_dir(run_dir: Path, task: str, step: int, seed: int, episodes: int, tag: str) -> Path:
    return run_dir / "evaluations" / task / f"step_{step}_seed_{seed}_n{episodes}_{tag}"


def result_row(task: str, result_path: Path) -> dict:
    result = json.loads(result_path.read_text())
    planning = result.get("timing", {}).get("ee_planning", {})
    videos = list(result_path.parent.glob("episode*.mp4"))
    return {
        "task": task,
        "status": "complete",
        "successes": int(result["successes"]),
        "episodes": int(result["episodes"]),
        "success_rate": float(result["success_rate"]),
        "elapsed_seconds": float(result["elapsed_seconds"]),
        "total_actions": int(result["total_actions"]),
        "dls_seconds_per_action": planning.get("mean_planning_wall_seconds"),
        "dls_success_rate": planning.get("fast_ik_success_rate"),
        "motiongen_fallback_rate": planning.get("motiongen_fallback_rate"),
        "video_count": len(videos),
        "video_bytes": sum(path.stat().st_size for path in videos),
        "result": str(result_path),
    }


def aggregate(rows: list[dict]) -> dict:
    complete = [row for row in rows if row["status"] == "complete"]
    episodes = sum(row["episodes"] for row in complete)
    successes = sum(row["successes"] for row in complete)
    return {
        "tasks_complete": len(complete),
        "tasks_total": len(TASKS),
        "successes": successes,
        "episodes": episodes,
        "success_rate": successes / episodes if episodes else None,
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in complete),
        "video_count": sum(row["video_count"] for row in complete),
    }


def write_report(output_dir: Path, payload: dict) -> None:
    write_json(output_dir / "summary.json", payload)
    lines = [
        f"# {payload['label']} 多检查点 DLS 评测",
        "",
        f"使用 `{payload['run_dir']}` 中同一训练曲线的检查点。固定回放 checkpoint "
        f"{payload['fixture_step']} 保存的同一组种子和语言指令；每任务"
        f"{payload['episodes_per_task']}次，保存视频。",
        "",
        "| checkpoint | 完成任务 | 成功 | 成功率 | DLS总用时 | 视频 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for checkpoint in payload["checkpoints"]:
        summary = checkpoint["aggregate"]
        rate = "-" if summary["success_rate"] is None else f"{summary['success_rate']:.1%}"
        lines.append(
            f"| {checkpoint['step']} | {summary['tasks_complete']}/{summary['tasks_total']} | "
            f"{summary['successes']}/{summary['episodes']} | {rate} | "
            f"{summary['elapsed_seconds'] / 60:.1f} min | {summary['video_count']} |"
        )
    for checkpoint in payload["checkpoints"]:
        lines += [
            "",
            f"## checkpoint {checkpoint['step']}",
            "",
            "| 任务 | 状态 | 成功 | DLS命中 | MotionGen回退 | 用时 | 视频 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in checkpoint["rows"]:
            if row["status"] != "complete":
                lines.append(f"| `{row['task']}` | failed | - | - | - | - | - |")
                continue
            hit = "-" if row["dls_success_rate"] is None else f"{row['dls_success_rate']:.1%}"
            fallback = (
                "-" if row["motiongen_fallback_rate"] is None
                else f"{row['motiongen_fallback_rate']:.1%}"
            )
            lines.append(
                f"| `{row['task']}` | complete | {row['successes']}/{row['episodes']} "
                f"({row['success_rate']:.0%}) | {hit} | {fallback} | "
                f"{row['elapsed_seconds'] / 60:.1f} min | {row['video_count']} |"
            )
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--label", default="Pi0")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--fixture-step", type=int, default=15000)
    parser.add_argument(
        "--fixture-run-dir",
        type=Path,
        default=HERE / "runs/pi0_ten_baseline100_b32_s20000",
    )
    parser.add_argument("--output-tag")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    args.fixture_run_dir = args.fixture_run_dir.resolve()
    output_dir = (args.output_dir or (
        run_dir / "dls_checkpoint_comparison" /
        f"steps_{'_'.join(map(str, args.steps))}_fixture{args.fixture_step}_seed{args.seed}_n{args.episodes}"
    )).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["ROBOTWIN_IK_FALLBACK"] = "1"
    os.environ["ROBOTWIN_PARALLEL_EE_PLANNING"] = "0"
    os.environ["ROBOTWIN_CUROBO_USE_CUDA_GRAPH"] = "0"
    tag = args.output_tag or f"dls_fixture{args.fixture_step}"
    payload = {
        "updated_at": datetime.now().isoformat(),
        "label": args.label,
        "method": "DLS with FK validation and MotionGen fallback",
        "run_dir": str(run_dir),
        "fixture_run_dir": str(args.fixture_run_dir),
        "fixture_step": args.fixture_step,
        "seed": args.seed,
        "episodes_per_task": args.episodes,
        "checkpoints": [],
    }
    write_report(output_dir, payload)

    for step in args.steps:
        checkpoint = run_dir / f"checkpoints/joint_pi0_ee_ten_lora/model/{step}"
        required = (checkpoint / "params", checkpoint / "assets", checkpoint / "_CHECKPOINT_METADATA")
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"checkpoint {step} is incomplete: {missing}")
        entry = {"step": step, "run_dir": str(run_dir), "rows": []}
        entry["aggregate"] = aggregate(entry["rows"])
        payload["checkpoints"].append(entry)
        for task in TASKS:
            fixture = (
                args.fixture_run_dir / "evaluations" / task /
                f"step_{args.fixture_step}_seed_{args.seed}_n{args.episodes}/episodes.json"
            )
            result_dir = evaluation_dir(run_dir, task, step, args.seed, args.episodes, tag)
            result = result_dir / "result.json"
            try:
                if not fixture.is_file():
                    raise FileNotFoundError(f"shared episode fixture is missing: {fixture}")
                if not result.is_file():
                    invoke(
                        "evaluate.py",
                        [
                            "--task", task,
                            "--run-dir", str(run_dir),
                            "--episodes", str(args.episodes),
                            "--seed", str(args.seed),
                            "--checkpoint-step", str(step),
                            "--output-tag", tag,
                            "--fixed-episodes", str(fixture),
                            "--restart-incomplete",
                            "--allow-fixed-video",
                        ],
                        output_dir / "logs",
                        evaluation=True,
                    )
                row = result_row(task, result)
            except BaseException as error:
                row = {
                    "task": task,
                    "status": "failed",
                    "reason": repr(error),
                    "traceback": traceback.format_exc(),
                }
            entry["rows"].append(row)
            entry["aggregate"] = aggregate(entry["rows"])
            payload["updated_at"] = datetime.now().isoformat()
            write_report(output_dir, payload)
            print(
                f"[step {step} / {task}] {row['status']} "
                f"({len(entry['rows'])}/{len(TASKS)}); report={output_dir / 'report.md'}",
                flush=True,
            )

    print(f"DLS checkpoint suite complete: {output_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
