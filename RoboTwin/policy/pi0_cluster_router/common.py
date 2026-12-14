"""Configuration for Top-3 routed cluster-LoRA composition fine-tuning."""

import importlib.util
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PI0 = HERE.parent / "pi0"
ROBOTWIN = HERE.parents[1]
SUPPORTED_TASKS = (
    "adjust_bottle", "click_alarmclock", "place_can_basket",
    "place_container_plate", "rotate_qrcode", "handover_block",
    "lift_pot", "open_laptop", "stack_blocks_two", "shake_bottle",
)
# Backwards-compatible default used by the original five-task configs/tests.
TASKS = SUPPORTED_TASKS[:5]
CLUSTERS = (8, 24, 3, 6, 9, 31, 23)
JOINT_REPO = "robotwin_five_pi0_ee"
CONFIG_NAME = "cluster7_top3_router_pi0_ee"


def read_settings(path=None):
    path = Path(path or HERE / "config.json").resolve()
    settings = json.loads(path.read_text())
    settings.setdefault("joint_repo", JOINT_REPO)
    settings.setdefault("config_name", CONFIG_NAME)
    for key in ("dataset_root", "pretrained_params", "cluster_training_summary",
                "bank_path", "bank_metadata", "source_joint_assets", "assets_root"):
        if key in settings:
            settings[key] = str((path.parent / Path(settings[key]).expanduser()).resolve())
    if "cluster_training_summaries" in settings:
        settings["cluster_training_summaries"] = [
            str((path.parent / Path(value).expanduser()).resolve())
            for value in settings["cluster_training_summaries"]]
    elif "cluster_training_summary" in settings:
        settings["cluster_training_summaries"] = [settings["cluster_training_summary"]]
    else:
        raise ValueError("A cluster training summary or summary list is required")
    clusters = settings.get("clusters")
    tasks = settings.get("tasks")
    if (not isinstance(tasks, list) or not tasks or len(set(tasks)) != len(tasks)
            or any(task not in SUPPORTED_TASKS for task in tasks)
            or not isinstance(clusters, list) or not clusters
            or len(set(clusters)) != len(clusters)
            or any(not isinstance(cluster, int) or not 0 <= cluster < 32 for cluster in clusters)):
        raise ValueError("Tasks must be unique supported tasks and clusters must be unique IDs in [0,31]")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", settings["config_name"]):
        raise ValueError("config_name must be a simple name")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", settings["joint_repo"]):
        raise ValueError("joint_repo must be a simple LeRobot repo name")
    for key in ("batch_size", "num_train_steps", "save_interval", "action_horizon",
                "router_top_k", "router_hidden_dim", "fsdp_devices"):
        if not isinstance(settings[key], int) or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if settings["router_top_k"] > len(clusters):
        raise ValueError("router_top_k cannot exceed the configured expert bank")
    if settings["action_horizon"] != 50:
        raise ValueError("The RoboTwin EE datasets use 50-step action chunks")
    if settings["num_workers"] < 0 or settings["warmup_steps"] < 0:
        raise ValueError("num_workers and warmup_steps must be nonnegative")
    return settings


def setup(settings):
    sys.path[:0] = [str(PI0 / "src"), str(HERE.parent), str(HERE)]
    os.environ["HF_LEROBOT_HOME"] = settings["dataset_root"]
    os.environ.setdefault("HF_DATASETS_CACHE", str(HERE / ".cache/hf_datasets"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def build_config(settings, run_dir, resume=False):
    setup(settings)
    if settings.get("experiment"):
        from pi0_cluster_router.experiments.config import build_experiment_config
        return build_experiment_config(settings, run_dir, resume)
    import flax.nnx as nnx
    from openpi.models.pi0 import Pi0Config
    from openpi.shared.nnx_utils import PathRegex
    from openpi.training.config import DataConfig, LeRobotRoboTwinEEDataConfig, TrainConfig
    from openpi.training.optimizer import CosineDecaySchedule
    from weight_loader import RoutedLoRABankWeightLoader

    model = Pi0Config(
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        action_horizon=settings["action_horizon"],
        lora_expert_bank_size=len(settings["clusters"]),
        lora_router_top_k=settings["router_top_k"],
        lora_router_hidden_dim=settings["router_hidden_dim"],
        lora_router_temperature=settings["router_temperature"],
        lora_router_balance_loss=settings["router_balance_loss"],
        lora_residual_scale=settings["residual_scale"],
    )

    class RouterTrainConfig(TrainConfig):
        @property
        def trainable_filter(self):
            # Train the MLP router, residual A/B and eta.  Historical bank,
            # backbone and control projections remain fixed.
            return nnx.All(
                nnx.Param,
                nnx.Any(
                    PathRegex(".*lora_router.*"),
                    nnx.All(
                        PathRegex(".*lora.*"),
                        nnx.Not(PathRegex(".*lora_bank.*")),
                    ),
                ),
            )

    freeze = nnx.Any(
        model.get_freeze_filter(),
        PathRegex(".*PaliGemma/img/.*"),
        PathRegex(".*lora_bank.*"),
    )
    steps = settings["num_train_steps"]
    return RouterTrainConfig(
        name=settings["config_name"],
        exp_name="model",
        project_name="robotwin_pi0_cluster_router",
        model=model,
        data=LeRobotRoboTwinEEDataConfig(
            repo_id=settings["joint_repo"], base_config=DataConfig(local_files_only=True)),
        freeze_filter=freeze,
        ema_decay=None,
        batch_size=settings["batch_size"],
        num_workers=settings["num_workers"],
        num_train_steps=steps,
        weight_loader=RoutedLoRABankWeightLoader(
            settings["pretrained_params"], settings["bank_path"]),
        lr_schedule=CosineDecaySchedule(
            warmup_steps=min(settings["warmup_steps"], steps - 1),
            peak_lr=settings["peak_lr"], decay_steps=steps),
        assets_base_dir=settings["assets_root"],
        checkpoint_base_dir=str(Path(run_dir) / "checkpoints"),
        save_interval=settings["save_interval"],
        keep_period=settings.get("keep_period"),
        log_interval=50,
        seed=settings["seed"],
        fsdp_devices=settings["fsdp_devices"],
        wandb_enabled=False,
        overwrite=False,
        resume=resume,
        policy_metadata={
            "action_representation": "absolute_world_ee_xyz_wxyz_gripper",
            "training_tasks": list(settings["tasks"]),
            "cluster_order": list(settings["clusters"]),
            "router_groups": 10,
            "router_top_k": settings["router_top_k"],
            "history_branch": "frozen_exact_weighted_delta",
            "residual_branch": "trainable_A_normal_B_zero",
        },
    )


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def latest_checkpoint(run_dir, step=None, settings=None, *, require_train_state=True):
    run_dir = Path(run_dir)
    settings = settings or read_settings(run_dir / "run_config.json")
    root = run_dir / "checkpoints" / settings["config_name"] / "model"
    candidates = [root / str(step)] if step is not None else sorted(
        (path for path in root.glob("*") if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name), reverse=True)
    for path in candidates:
        if ((path / "_CHECKPOINT_METADATA").is_file()
                and (path / "params").is_dir()
                and (not require_train_state or (path / "train_state").is_dir())
                and (path / "assets" / settings["joint_repo"] / "norm_stats.json").is_file()):
            return path
    raise FileNotFoundError(f"No committed routed checkpoint under {root}")
