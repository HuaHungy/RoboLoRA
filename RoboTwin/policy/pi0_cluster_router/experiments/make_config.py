"""Generate portable router-ablation configurations.

The historical A--E names are kept unchanged. New names are deliberately
explicit so their checkpoints cannot be confused with an earlier run:
``C_LR2``, ``C_LR2_ROUTER2``, ``C_LR4``, ``C_LR4_ROUTER2``,
``D_LR1``, ``E_LR1``, ``F8`` and ``F32``.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from common import read_settings, setup, write_json

VARIANTS = (
    "A", "B", "C", "D", "E", "C_LR2", "C_LR2_ROUTER2", "C_LR4",
    "C_LR4_ROUTER2", "D_LR1", "E_LR1", "F8", "F32",
)
TRAIN_BANK = {"B", "D", "E", "D_LR1", "E_LR1", "F8", "F32"}
REGULARIZED = {
    "C", "D", "E", "C_LR2", "C_LR2_ROUTER2", "C_LR4", "C_LR4_ROUTER2",
    "D_LR1", "E_LR1", "F8", "F32",
}
PAIRWISE = {"E", "E_LR1", "F8", "F32"}
MATCHING = {"F8", "F32"}

# The optimizer has one cosine schedule. These pairs express the desired
# independent peak rates without changing the optimizer state layout:
# router_peak_lr, residual_lora_scale relative to that router schedule.
LR_VARIANTS = {
    "C_LR2": (1e-5, 2.0),
    "C_LR2_ROUTER2": (2e-5, 1.0),
    "C_LR4": (1e-5, 4.0),
    "C_LR4_ROUTER2": (2e-5, 2.0),
}
DEFAULT_RANKING = HERE / "experiments/ten_task_cluster_ranking.csv"


def _episode_prompts(settings):
    """Read exact prompts and their canonical benchmark for each episode."""
    root = Path(settings["dataset_root"]) / settings["joint_repo"] / "meta"
    # tasks.jsonl maps numeric language IDs, not benchmark names. Canonical
    # benchmark names come from source_episodes.jsonl.
    tasks_path = root / "episodes.jsonl"
    source_path = root / "source_episodes.jsonl"
    if not tasks_path.is_file() or not source_path.is_file():
        raise FileNotFoundError(
            "Matching variants require meta/episodes.jsonl and meta/source_episodes.jsonl "
            f"under {root}"
        )
    prompts = {}
    for line in tasks_path.read_text().splitlines():
        row = json.loads(line)
        values = row.get("tasks", [])
        if not values:
            raise ValueError(
                f"Episode {row.get('episode_index')} has no language prompt"
            )
        index = int(row["episode_index"])
        if index in prompts or len(values) != 1:
            raise ValueError(f"Expected one prompt per unique episode: {index}")
        prompts[index] = str(values[0])
    canonical = {}
    for line in source_path.read_text().splitlines():
        row = json.loads(line)
        index = int(row["episode_index"])
        if index in canonical:
            raise ValueError(f"Duplicate source episode: {index}")
        canonical[index] = str(row["task"])
    if set(prompts) != set(canonical):
        raise ValueError(
            "episodes.jsonl and source_episodes.jsonl episode indexes differ"
        )
    if set(canonical.values()) != set(settings["tasks"]):
        raise ValueError("Source benchmarks differ from the configured tasks")
    return [(prompts[index], canonical[index]) for index in sorted(prompts)]


def _matching_tables(settings, clusters, ranking_path):
    """Build prompt-token -> expert teacher rows from the affinity ranking."""
    if not ranking_path.is_file():
        raise FileNotFoundError(f"Missing per-task affinity ranking: {ranking_path}")
    ranking = {}
    with ranking_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            task = row["task"]
            cluster = int(row["cluster_id"])
            if cluster not in clusters:
                continue
            score = float(row["vector_affinity_score"])
            if not math.isfinite(score) or score < 0:
                raise ValueError(f"Invalid affinity score for {task}/{cluster}")
            ranking.setdefault(task, []).append((int(row["rank"]), cluster, score))
    choices = {}
    for task, rows in ranking.items():
        if len(rows) != len(clusters) or len({row[1] for row in rows}) != len(clusters):
            raise ValueError(
                f"Ranking must contain each candidate exactly once: {task}"
            )
        rows.sort(key=lambda item: (-item[2], item[1]))
        selected = rows[0]
        if selected[2] <= 0:
            raise ValueError(f"No positive affinity for task {task}")
        # This is a hard task teacher, not a calibrated confidence estimate.
        choices[task] = (selected[1], 1.0)
    missing = sorted(set(settings["tasks"]) - set(choices))
    if missing:
        raise ValueError(
            f"Affinity ranking has no configured expert for tasks: {missing}"
        )

    # Old A--E config generation never imports the tokenizer. Matching runs
    # already require OPENPI_DATA_HOME to contain the PaliGemma tokenizer.
    from openpi.models.tokenizer import PaligemmaTokenizer

    tokenizer = PaligemmaTokenizer(max_len=48)
    cluster_to_expert = {cluster: index for index, cluster in enumerate(clusters)}
    rows = {}
    for prompt, task in _episode_prompts(settings):
        cluster, confidence = choices[task]
        tokens, mask = tokenizer.tokenize(prompt)
        key = (
            tuple(int(value) for value in tokens),
            tuple(bool(value) for value in mask),
        )
        if key in rows and rows[key]["expert"] != cluster_to_expert[cluster]:
            raise ValueError(
                f"Tokenized prompt maps to conflicting teacher experts: {prompt!r}"
            )
        rows[key] = {
            "tokens": list(key[0]),
            "mask": list(key[1]),
            "expert": cluster_to_expert[cluster],
            "confidence": float(confidence),
        }
    values = list(rows.values())
    return {
        "matching_enabled": True,
        "matching_prompt_token_ids": [row["tokens"] for row in values],
        "matching_prompt_token_mask": [row["mask"] for row in values],
        "matching_prompt_expert_indices": [row["expert"] for row in values],
        "matching_prompt_confidences": [row["confidence"] for row in values],
        "matching_bias_max": 0.6931471805599453,
        "matching_bias_decay_steps": 2000,
        "matching_loss_weight": 1e-3,
        "matching_task_to_cluster": {
            task: choices[task][0]
            for task in sorted(choices)
            if task in settings["tasks"]
        },
        "matching_scope": "configured_expert_bank",
        "matching_ranking": str(ranking_path),
        "matching_prompt_rows": len(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=HERE / "config_ten_top8_baseline100_b32_s10000.json",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pretrained-params", type=Path)
    parser.add_argument("--bank-path", type=Path)
    parser.add_argument("--bank-metadata", type=Path)
    parser.add_argument("--matching-ranking", type=Path, default=DEFAULT_RANKING)
    parser.add_argument("--entropy-weight", type=float, default=1e-3)
    parser.add_argument("--pairwise-weight", type=float, default=1e-3)
    parser.add_argument("--lora-lr-scale", type=float)
    args = parser.parse_args()

    settings = read_settings(args.base_config)
    if settings["joint_repo"] != "robotwin_ten_pi0_ee_subset10_seed42":
        raise ValueError("These ablations require the ten-task 100-trajectory dataset")
    for key in ("pretrained_params", "bank_path", "bank_metadata"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = str(value.expanduser().resolve())
    if args.matching_ranking is not None:
        args.matching_ranking = args.matching_ranking.expanduser().resolve()
    setup(settings)

    # F32 is generated from the supplied 32-expert bank metadata, preserving
    # its expert order. F8 keeps the checked-in eight-expert order.
    metadata = json.loads(Path(settings["bank_metadata"]).read_text())
    if args.variant == "F32":
        order = metadata.get("cluster_order", [])
        if (
            len(order) != 32
            or any(type(k) is not int for k in order)
            or set(order) != set(range(32))
        ):
            raise ValueError("F32 requires exactly the unique cluster IDs 0..31")
        settings["clusters"] = list(metadata["cluster_order"])
    elif args.variant == "F8" and len(metadata.get("cluster_order", [])) != 8:
        raise ValueError("F8 requires bank metadata with exactly 8 experts")

    settings.update(
        config_name=f"router_ablation_{args.variant}_ten100",
        batch_size=32,
        num_train_steps=5000,
        save_interval=1000,
        keep_period=1000,
        fsdp_devices=1,
        peak_lr=1e-5,
        warmup_steps=500,
        seed=42,
    )
    experiment = {
        "variant": args.variant,
        "train_bank": args.variant in TRAIN_BANK,
        "entropy_weight": args.entropy_weight if args.variant in REGULARIZED else 0.0,
        "grouped_balance": args.variant in REGULARIZED,
        "pairwise_weight": args.pairwise_weight if args.variant in PAIRWISE else 0.0,
        "pairwise_threshold": 0.8,
        "regularization_warmup": 500,
        "lora_lr_scale": args.lora_lr_scale
        if args.lora_lr_scale is not None
        else LR_VARIANTS.get(
            args.variant,
            (1e-5, 0.5 if args.variant in {"B", "D", "E"} else 1.0),
        )[1],
    }
    if args.variant in LR_VARIANTS:
        settings["peak_lr"] = LR_VARIANTS[args.variant][0]
    if args.variant in MATCHING:
        experiment.update(
            _matching_tables(
                settings, list(settings["clusters"]), args.matching_ranking
            )
        )
        # Pin the evidence used to generate the teacher; absolute paths alone
        # do not identify which ranking or dataset metadata was used.
        meta = Path(settings["dataset_root"]) / settings["joint_repo"] / "meta"
        settings["matching_source_sha256"] = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                args.matching_ranking,
                meta / "episodes.jsonl",
                meta / "source_episodes.jsonl",
            )
        }
    settings["experiment"] = experiment
    if metadata["cluster_order"] != settings["clusters"]:
        raise ValueError("Bank cluster order differs from configuration")
    settings["experiment_bank_sha256"] = metadata["sha256"]
    from prepare import validate_reusable_bank

    validate_reusable_bank(settings)

    from pi0_cluster_router.experiments.config import build_experiment_config

    build_experiment_config(settings, HERE / "runs/_config_check")
    output = args.output or HERE / "experiments/generated" / f"{args.variant}.json"
    if output.exists():
        existing = json.loads(output.read_text())
        # The first LR release wrote an explicit disabled flag. Treat it as
        # equivalent to the original default, but preserve the file verbatim
        # so a run using that exact config remains resumable.
        candidate = json.loads(json.dumps(settings))
        for config in (existing, candidate):
            if config.get("experiment", {}).get("matching_enabled") is False:
                config["experiment"].pop("matching_enabled")
        if existing != candidate:
            raise FileExistsError(f"Config differs: choose a new --output: {output}")
        print(output.resolve())
        return
    write_json(output, settings)
    print(output.resolve())


if __name__ == "__main__":
    main()
