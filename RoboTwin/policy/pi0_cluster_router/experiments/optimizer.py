"""Disjoint AdamW groups. Never chain optax.masked transforms with pass-through gradients."""

import dataclasses
import jax
import optax


def group_labels(params):
    def label(path, value):
        names = "/".join(str(getattr(p, "key", getattr(p, "name", p))) for p in path)
        if "lora_router_" in names:
            return "router"
        if "lora" in names:
            return "expert"
        raise ValueError(f"Unexpected trainable parameter: {names}")

    return jax.tree_util.tree_map_with_path(label, params)


@dataclasses.dataclass(frozen=True)
class GroupedAdamW:
    lora_lr_scale: float = 1.0
    weight_decay: float = 1e-10
    clip_gradient_norm: float = 1.0

    def create(self, lr, weight_decay_mask=None):
        if not 0 < self.lora_lr_scale <= 1:
            raise ValueError("lora_lr_scale must be in (0,1]")

        def adam(schedule):
            return optax.adamw(
                schedule,
                b1=0.9,
                b2=0.95,
                eps=1e-8,
                weight_decay=self.weight_decay,
                mask=weight_decay_mask,
            )

        return optax.chain(
            optax.clip_by_global_norm(self.clip_gradient_norm),
            optax.multi_transform(
                {
                    "router": adam(lr),
                    "expert": adam(lambda step: lr(step) * self.lora_lr_scale),
                },
                group_labels,
            ),
        )
