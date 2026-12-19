"""Small, JAX-compatible helpers for task-to-expert teacher guidance.

The teacher is used only during training.  It identifies a training example by
the exact tokenized prompt that came from the merged LeRobot dataset, then gives
the affinity-selected expert a temporary logit bias and a cross-entropy signal.
At inference there are no labels and these functions are not called.
"""

import jax
import jax.numpy as jnp


def prompt_targets(
    prompt, prompt_mask, target_tokens, target_masks, expert_indices, confidences
):
    """Return ``(expert_index, confidence, valid)`` for each prompt in a batch.

    ``target_tokens`` and ``target_masks`` are fixed-size rows serialized in the
    experiment config.  Comparing both tokens and masks avoids treating a
    shorter prompt padded with zeros as another prompt.
    """
    if target_tokens is None or target_masks is None:
        batch = prompt.shape[0]
        return (
            jnp.full((batch,), -1, dtype=jnp.int32),
            jnp.zeros((batch,), dtype=jnp.float32),
            jnp.zeros((batch,), dtype=bool),
        )
    target_tokens = jnp.asarray(target_tokens, dtype=prompt.dtype)
    target_masks = jnp.asarray(target_masks, dtype=bool)
    expert_indices = jnp.asarray(expert_indices, dtype=jnp.int32)
    confidences = jnp.asarray(confidences, dtype=jnp.float32)
    equal_tokens = prompt[:, None, :] == target_tokens[None, :, :]
    equal_masks = prompt_mask[:, None, :] == target_masks[None, :, :]
    matches = jnp.all(equal_tokens & equal_masks, axis=-1)
    valid = jnp.any(matches, axis=1)
    row = jnp.argmax(matches.astype(jnp.int32), axis=1)
    indices = expert_indices[row]
    confidence = confidences[row]
    return (
        jnp.where(valid, indices, -1),
        jnp.where(valid, confidence, 0.0),
        valid,
    )


def teacher_ramp(step, decay_steps):
    """One-to-zero linear ramp used to make the teacher an early guide."""
    if decay_steps <= 0:
        return jnp.asarray(0.0, dtype=jnp.float32)
    return 1.0 - jnp.clip(jnp.asarray(step, dtype=jnp.float32) / decay_steps, 0.0, 1.0)


def add_teacher_bias(logits, targets, confidences, step, decay_steps, max_bias):
    """Bias the matching expert in every router group during early training."""
    expert_count = logits.shape[-1]
    valid = (targets >= 0) & (targets < expert_count)
    safe_targets = jnp.clip(targets, 0, expert_count - 1)
    one_hot = jax.nn.one_hot(safe_targets, expert_count, dtype=logits.dtype)
    one_hot = one_hot * valid[:, None].astype(logits.dtype)
    strength = (
        jnp.asarray(max_bias, dtype=logits.dtype)
        * teacher_ramp(step, decay_steps)
        * confidences.astype(logits.dtype)
    )
    return logits + strength[:, None, None] * one_hot[:, None, :]


def teacher_cross_entropy(logits, targets, confidences):
    """Cross-entropy for the task teacher, returning zero when no row matches."""
    expert_count = logits.shape[-1]
    safe_targets = jnp.clip(targets, 0, expert_count - 1)
    valid = ((targets >= 0) & (targets < expert_count)).astype(logits.dtype)
    one_hot = jax.nn.one_hot(safe_targets, expert_count, dtype=logits.dtype)
    log_prob = jax.nn.log_softmax(logits, axis=-1)
    per_group = -jnp.sum(one_hot[:, None, :] * log_prob, axis=-1)
    weighted = per_group * confidences.astype(logits.dtype)[:, None]
    denom = jnp.maximum(jnp.sum(valid), 1.0)
    return jnp.sum(weighted * valid[:, None]) / (denom * logits.shape[1])
