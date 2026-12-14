"""Generate an independent, portable-on-this-server A–E run configuration."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from common import read_settings, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=list("ABCDE"), required=True)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=HERE / "config_ten_top8_baseline100_b32_s10000.json",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pretrained-params", type=Path)
    parser.add_argument("--bank-path", type=Path)
    parser.add_argument("--bank-metadata", type=Path)
    parser.add_argument("--entropy-weight", type=float, default=1e-3)
    parser.add_argument("--pairwise-weight", type=float, default=1e-3)
    parser.add_argument("--lora-lr-scale", type=float)
    args = parser.parse_args()
    settings = read_settings(args.base_config)
    if settings["joint_repo"] != "robotwin_ten_pi0_ee_subset10_seed42":
        raise ValueError("First ablations require the ten-task 100-trajectory dataset")
    train_bank = args.variant in "BDE"
    regularized = args.variant in "CDE"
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
    for key in ("pretrained_params", "bank_path", "bank_metadata"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = str(value.expanduser().resolve())
    settings["experiment"] = {
        "variant": args.variant,
        "train_bank": train_bank,
        "entropy_weight": args.entropy_weight if regularized else 0.0,
        "grouped_balance": regularized,
        "pairwise_weight": args.pairwise_weight if args.variant == "E" else 0.0,
        "pairwise_threshold": 0.8,
        "regularization_warmup": 500,
        "lora_lr_scale": args.lora_lr_scale
        if args.lora_lr_scale is not None
        else (0.5 if train_bank else 1.0),
    }
    metadata = json.loads(Path(settings["bank_metadata"]).read_text())
    if metadata["cluster_order"] != settings["clusters"]:
        raise ValueError("Bank cluster order differs from configuration")
    settings["experiment_bank_sha256"] = metadata["sha256"]
    from common import setup

    setup(settings)
    from pi0_cluster_router.experiments.config import build_experiment_config

    build_experiment_config(settings, HERE / "runs/_config_check")
    output = args.output or HERE / "experiments/generated" / f"{args.variant}.json"
    if output.exists() and json.loads(output.read_text()) != settings:
        raise FileExistsError(f"Config differs: choose a new --output: {output}")
    write_json(output, settings)
    print(output.resolve())


if __name__ == "__main__":
    main()
