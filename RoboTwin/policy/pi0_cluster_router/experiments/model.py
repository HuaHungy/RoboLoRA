"""Experiment-only flow-matching objective and routing telemetry."""

import dataclasses
import math

import flax.traverse_util
import jax
import jax.numpy as jnp
from flax import nnx
from openpi.models import model as model_lib
from openpi.models.pi0 import Pi0, Pi0Config, make_attn_mask, topk_router_weights

from .losses import pairwise_penalty, routing_statistics
from .matching import (
    add_teacher_bias,
    prompt_targets,
    teacher_cross_entropy,
    teacher_ramp,
)


@dataclasses.dataclass(frozen=True)
class Options:
    variant: str = "A"
    train_bank: bool = False
    entropy_weight: float = 0.0
    grouped_balance: bool = False
    pairwise_weight: float = 0.0
    pairwise_threshold: float = 0.8
    regularization_warmup: int = 500
    lora_lr_scale: float = 1.0
    matching_enabled: bool = False
    matching_prompt_token_ids: tuple = ()
    matching_prompt_token_mask: tuple = ()
    matching_prompt_expert_indices: tuple = ()
    matching_prompt_confidences: tuple = ()
    matching_bias_max: float = 0.6931471805599453
    matching_bias_decay_steps: int = 2000
    matching_loss_weight: float = 1e-3
    # Provenance only; it does not participate in the compiled model graph.
    matching_task_to_cluster: dict = dataclasses.field(
        default_factory=dict, compare=False, hash=False
    )
    matching_scope: str = ""
    matching_ranking: str = ""
    matching_prompt_rows: int = 0

    def __post_init__(self):
        # JSON turns tuples into lists. Keep the static teacher table immutable
        # and hashable when a config is restored on a different machine.
        for name in ("matching_prompt_token_ids", "matching_prompt_token_mask"):
            object.__setattr__(
                self, name, tuple(tuple(row) for row in getattr(self, name))
            )
        for name in ("matching_prompt_expert_indices", "matching_prompt_confidences"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not all(
            math.isfinite(value)
            for value in (
                self.entropy_weight,
                self.pairwise_weight,
                self.pairwise_threshold,
                self.lora_lr_scale,
                self.matching_bias_max,
                self.matching_loss_weight,
            )
        ):
            raise ValueError("Experiment coefficients must be finite")
        valid_variants = {
            "A",
            "B",
            "C",
            "D",
            "E",
            "C_LR2",
            "C_LR2_ROUTER2",
            "C_LR4",
            "C_LR4_ROUTER2",
            "D_LR1",
            "E_LR1",
            "F8",
            "F32",
        }
        if self.variant not in valid_variants:
            raise ValueError(f"variant must be one of {sorted(valid_variants)}")
        if (
            min(self.entropy_weight, self.pairwise_weight, self.regularization_warmup)
            < 0
        ):
            raise ValueError("Regularization coefficients/warmup must be nonnegative")
        if self.pairwise_weight and not self.train_bank:
            raise ValueError("A pairwise expert loss has no effect on a frozen bank")
        if not -1 < self.pairwise_threshold < 1 or not 0 < self.lora_lr_scale:
            raise ValueError("Invalid threshold or learning-rate scale")
        if self.matching_enabled:
            sizes = {
                len(self.matching_prompt_token_ids),
                len(self.matching_prompt_token_mask),
                len(self.matching_prompt_expert_indices),
                len(self.matching_prompt_confidences),
            }
            if len(sizes) != 1 or 0 in sizes:
                raise ValueError(
                    "Matching prompt tables must have the same non-zero length"
                )
            widths = {
                len(row)
                for row in self.matching_prompt_token_ids
                + self.matching_prompt_token_mask
            }
            if len(widths) != 1 or 0 in widths:
                raise ValueError("Matching token/mask rows must have one nonzero width")
            if any(
                not isinstance(i, int) or i < 0
                for i in self.matching_prompt_expert_indices
            ):
                raise ValueError("Teacher expert indices must be nonnegative integers")
            if any(
                not math.isfinite(c) or not 0 <= c <= 1
                for c in self.matching_prompt_confidences
            ):
                raise ValueError("Teacher confidences must lie in [0, 1]")
            seen = {}
            for ids, mask, expert in zip(
                self.matching_prompt_token_ids,
                self.matching_prompt_token_mask,
                self.matching_prompt_expert_indices,
            ):
                key = (ids, mask)
                if key in seen and seen[key] != expert:
                    raise ValueError(
                        "Conflicting teacher labels for the same tokenized prompt"
                    )
                seen[key] = expert
            if self.matching_bias_decay_steps < 0 or self.matching_bias_max < 0:
                raise ValueError("Matching bias settings must be nonnegative")
            if self.matching_loss_weight < 0:
                raise ValueError("Matching loss weight must be nonnegative")


@dataclasses.dataclass(frozen=True)
class ExperimentPi0Config(Pi0Config):
    options: Options = Options()

    def create(self, rng):
        return ExperimentPi0(self, nnx.Rngs(rng))


class ExperimentPi0(Pi0):
    def __init__(self, config, rngs):
        if config.options.matching_enabled:
            if (
                max(config.options.matching_prompt_expert_indices)
                >= config.lora_expert_bank_size
            ):
                raise ValueError(
                    "Teacher expert index exceeds the configured bank size"
                )
            if len(config.options.matching_prompt_token_ids[0]) != config.max_token_len:
                raise ValueError(
                    "Teacher token length differs from the model tokenizer"
                )
        super().__init__(config, rngs)
        self.experiment_options = config.options

    def routing_logits(self, prefix_tokens, prefix_mask):
        mask = prefix_mask.astype(jnp.float32)[..., None]
        feature = jnp.sum(prefix_tokens.astype(jnp.float32) * mask, axis=1)
        feature /= jnp.maximum(jnp.sum(mask, axis=1), 1)
        logits = self.lora_router_out(jax.nn.gelu(self.lora_router_in(feature)))
        return (
            logits.reshape(feature.shape[0], 10, self.lora_expert_bank_size)
            / self.lora_router_temperature
        )

    def compute_loss_with_metrics(
        self, rng, observation, actions, *, train=False, step=0
    ):
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = model_lib.preprocess_observation(
            preprocess_rng, observation, train=train
        )
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, actions.shape[:-2]) * 0.999 + 0.001
        x_t = time[..., None, None] * noise + (1 - time[..., None, None]) * actions
        u_t = noise - actions
        prefix_tokens, prefix_mask, prefix_ar = self.embed_prefix(observation)
        logits = self.routing_logits(prefix_tokens, prefix_mask)
        options = self.experiment_options
        matching_loss = jnp.asarray(0.0)
        matching_valid_fraction = jnp.asarray(0.0)
        matching_bias = jnp.asarray(0.0)
        if options.matching_enabled and observation.tokenized_prompt is not None:
            targets, confidence, valid = prompt_targets(
                observation.tokenized_prompt,
                observation.tokenized_prompt_mask,
                options.matching_prompt_token_ids,
                options.matching_prompt_token_mask,
                options.matching_prompt_expert_indices,
                options.matching_prompt_confidences,
            )
            matching_valid_fraction = jnp.mean(valid.astype(jnp.float32))
            if train:
                guided_logits = add_teacher_bias(
                    logits,
                    targets,
                    confidence,
                    step,
                    options.matching_bias_decay_steps,
                    options.matching_bias_max,
                )
                matching_bias = options.matching_bias_max * teacher_ramp(
                    step, options.matching_bias_decay_steps
                )
                matching_loss = (
                    options.matching_loss_weight
                    * teacher_ramp(step, options.matching_bias_decay_steps)
                    * teacher_cross_entropy(logits, targets, confidence)
                )
            else:
                guided_logits = logits
        else:
            guided_logits = logits
        weights = topk_router_weights(guided_logits, self.lora_router_top_k)
        suffix_tokens, suffix_mask, suffix_ar = self.embed_suffix(
            observation, x_t, time
        )
        mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar = jnp.concatenate([prefix_ar, suffix_ar], axis=0)
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            positions=jnp.cumsum(mask, axis=1) - 1,
            mask=make_attn_mask(mask, ar),
            router_weights=weights,
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        fm = jnp.mean(jnp.square(v_t - u_t))
        _soft, entropy, grouped_balance, importance, hits = routing_statistics(
            guided_logits, self.lora_router_top_k
        )
        if options.grouped_balance:
            balance = grouped_balance
        else:
            legacy_importance = jnp.mean(weights, axis=(0, 1))
            balance = self.lora_expert_bank_size * jnp.sum(legacy_importance**2) - 1
        pair, cosine = jnp.asarray(0.0), jnp.asarray(0.0)
        if options.pairwise_weight:
            params = flax.traverse_util.flatten_dict(
                nnx.state(self.PaliGemma.llm, nnx.Param).to_pure_dict(), sep="/"
            )
            values = [
                pairwise_penalty(
                    params[key], params[key[:-1] + "b"], options.pairwise_threshold
                )
                for key in sorted(params)
                if key.endswith("lora_bank_a")
            ]
            if len(values) != 10:
                raise ValueError(f"Expected 10 bank A/B groups, found {len(values)}")
            pair = jnp.mean(jnp.stack([x[0] for x in values]))
            cosine = jnp.mean(jnp.stack([x[1] for x in values]))
        ramp = jnp.minimum(
            (jnp.asarray(step) + 1) / max(options.regularization_warmup, 1), 1.0
        )
        entropy_loss = jnp.mean(entropy)
        aux = (
            self.lora_router_balance_loss * balance
            + ramp
            * (options.entropy_weight * entropy_loss + options.pairwise_weight * pair)
            + matching_loss
        )
        metrics = {
            "fm_loss": fm,
            "aux_loss": aux,
            "entropy_loss": entropy_loss,
            "balance_loss": balance,
            "pairwise_loss": pair,
            "pairwise_cosine": cosine,
            "regularization_ramp": ramp,
            "routing_max_share": jnp.max(importance),
            "routing_entropy_min": jnp.min(jnp.mean(entropy, axis=0)),
            "matching_loss": matching_loss,
            "matching_valid_fraction": matching_valid_fraction,
            "matching_bias": matching_bias,
        }
        for g in range(10):
            metrics[f"route_entropy_g{g}"] = jnp.mean(entropy[:, g])
            for k in range(self.lora_expert_bank_size):
                metrics[f"route_mass_g{g}_e{k}"] = jnp.mean(weights[:, g, k])
                metrics[f"route_hit_g{g}_e{k}"] = hits[g, k]
        return fm + aux, metrics

    def compute_loss(self, rng, observation, actions, *, train=False):
        loss, _ = self.compute_loss_with_metrics(rng, observation, actions, train=train)
        return jnp.broadcast_to(loss, actions.shape[:-1])
