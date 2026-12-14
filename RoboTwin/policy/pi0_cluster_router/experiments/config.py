"""Only explicitly opted-in settings use these parameter scopes and optimizer."""

import dataclasses
import flax.nnx as nnx
from openpi.shared.nnx_utils import PathRegex
from openpi.training.config import TrainConfig
from .model import ExperimentPi0Config, Options
from .optimizer import GroupedAdamW


@dataclasses.dataclass
class ExperimentTrainConfig(TrainConfig):
    train_bank: bool = False

    @property
    def trainable_filter(self):
        branch = (
            PathRegex(".*lora_bank.*")
            if self.train_bank
            else nnx.All(PathRegex(".*lora.*"), nnx.Not(PathRegex(".*lora_bank.*")))
        )
        return nnx.All(nnx.Param, nnx.Any(PathRegex(".*lora_router.*"), branch))


def build_experiment_config(settings, run_dir, resume=False):
    from pi0_cluster_router.common import build_config

    legacy = dict(settings)
    options = Options(**legacy.pop("experiment"))
    base = build_config(legacy, run_dir, resume)
    values = {
        field.name: getattr(base, field.name)
        for field in dataclasses.fields(TrainConfig)
    }
    model_values = {
        field.name: getattr(base.model, field.name)
        for field in dataclasses.fields(base.model)
    }
    model_values.update(lora_residual_enabled=not options.train_bank, options=options)
    model = ExperimentPi0Config(**model_values)
    frozen = [model.get_freeze_filter(), PathRegex(".*PaliGemma/img/.*")]
    if not options.train_bank:
        frozen.append(PathRegex(".*lora_bank.*"))
    values.update(
        model=model,
        freeze_filter=nnx.Any(*frozen),
        train_bank=options.train_bank,
        optimizer=GroupedAdamW(lora_lr_scale=options.lora_lr_scale),
    )
    values["policy_metadata"] = {
        **base.policy_metadata,
        "experiment": dataclasses.asdict(options),
        "history_branch": "trainable_historical_experts"
        if options.train_bank
        else "frozen_exact_weighted_delta",
        "residual_branch": "absent"
        if options.train_bank
        else "trainable_A_normal_B_zero",
    }
    return ExperimentTrainConfig(**values)
