"""Experiment-only train step; legacy train.py and train_loop.py stay unchanged."""

import dataclasses
import json
from pathlib import Path
import flax.nnx as nnx
import jax
import optax


def train_step(config, rng, state, batch):
    model = nnx.merge(state.model_def, state.params)
    model.train()

    def objective(model, rng, obs, actions):
        return model.compute_loss_with_metrics(
            rng, obs, actions, train=True, step=state.step
        )

    (loss, info), grads = nnx.value_and_grad(
        objective, argnums=nnx.DiffState(0, config.trainable_filter), has_aux=True
    )(model, jax.random.fold_in(rng, state.step), *batch)
    params = state.params.filter(config.trainable_filter)
    updates, opt_state = state.tx.update(grads, state.opt_state, params)
    nnx.update(model, optax.apply_updates(params, updates))
    new_params = nnx.state(model)
    new_state = dataclasses.replace(
        state, step=state.step + 1, params=new_params, opt_state=opt_state
    )
    if state.ema_decay is not None:
        raise ValueError("Experimental runs require ema_decay=None")
    from openpi.shared.nnx_utils import PathRegex

    router_filter = PathRegex(".*lora_router.*")
    schedule = config.lr_schedule.create()
    info.update(
        loss=loss,
        grad_norm=optax.global_norm(grads),
        router_grad_norm=optax.global_norm(grads.filter(router_filter)),
        expert_grad_norm=optax.global_norm(grads.filter(nnx.Not(router_filter))),
        update_norm=optax.global_norm(updates),
        trainable_param_norm=optax.global_norm(params),
        router_lr=schedule(state.step),
        expert_lr=schedule(state.step) * config.optimizer.lora_lr_scale,
    )
    return new_state, info


def install(trainer, run_dir):
    trainer.train_step = train_step
    # Existing loop calls wandb.log even in disabled mode. Persist its metrics
    # in this dedicated training process without modifying the shared loop.
    import wandb
    import numpy as np

    path = Path(run_dir) / "reports/experiment_metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    original_init = trainer.init_wandb

    def init_wandb(*args, **kwargs):
        result = original_init(*args, **kwargs)
        # wandb.init replaces wandb.log, including in disabled mode. Install
        # the local writer only after that replacement has happened.
        original_log = wandb.log

        def log(metrics, step=None, **log_kwargs):
            record = {
                "step": step,
                **{k: float(np.asarray(v)) for k, v in metrics.items()},
            }
            with path.open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            return original_log(metrics, step=step, **log_kwargs)

        wandb.log = log
        return result

    trainer.init_wandb = init_wandb
