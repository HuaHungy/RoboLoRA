"""Small, differentiable objectives; no model or optimizer side effects."""

import jax
import jax.numpy as jnp


def routing_statistics(logits, top_k):
    soft = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    values, indices = jax.lax.top_k(logits.astype(jnp.float32), top_k)
    selected = jax.nn.softmax(values, axis=-1)
    entropy = -jnp.sum(selected * jnp.log(jnp.maximum(selected, 1e-8)), axis=-1)
    entropy = entropy / jnp.log(jnp.asarray(max(top_k, 2), jnp.float32))
    # Global logical batch under JAX sharding; do not average across groups first.
    importance = jnp.mean(soft, axis=0)
    balance = jnp.mean(soft.shape[-1] * jnp.sum(importance**2, axis=-1) - 1)
    hits = jnp.mean(jnp.sum(jax.nn.one_hot(indices, soft.shape[-1]), axis=-2), axis=0)
    return soft, entropy, balance, importance, hits


def effective_gram(a, b):
    """[layer,expert,...,in,rank] AB Gram -> [layer,expert,expert].

    Independent head/gate dimensions are summed; no dense delta W is built.
    Current Pi0 expert alpha/rank=1 for both rank16 and rank32 branches.
    """
    a, b = a.astype(jnp.float32), b.astype(jnp.float32)

    def one(ai, bi, aj, bj):
        ac = jnp.swapaxes(ai, -1, -2) @ aj
        bd = bi @ jnp.swapaxes(bj, -1, -2)
        product = ac * bd
        return jnp.sum(product, axis=tuple(range(1, product.ndim)))

    ae, be = jnp.moveaxis(a, 1, 0), jnp.moveaxis(b, 1, 0)
    gram = jax.vmap(
        lambda ai, bi: jax.vmap(lambda aj, bj: one(ai, bi, aj, bj))(ae, be)
    )(ae, be)
    return jnp.moveaxis(gram, -1, 0)


def effective_cosine(a, b):
    gram = effective_gram(a, b)
    norms2 = jnp.maximum(jnp.diagonal(gram, axis1=-2, axis2=-1), 0)
    denom = jnp.sqrt(jnp.maximum(norms2[..., :, None] * norms2[..., None, :], 1e-20))
    return jnp.clip(gram / denom, -1, 1), norms2


def pairwise_penalty(a, b, threshold=0.8):
    cos, norms2 = effective_cosine(a, b)
    mask = jnp.triu(jnp.ones(cos.shape[-2:], dtype=bool), k=1)
    valid = mask & (norms2[..., :, None] > 1e-12) & (norms2[..., None, :] > 1e-12)
    denominator = jnp.maximum(jnp.sum(valid), 1)
    loss = jnp.sum(jnp.where(valid, jax.nn.relu(cos - threshold) ** 2, 0)) / denominator
    mean_cos = jnp.sum(jnp.where(valid, cos, 0)) / denominator
    return loss, mean_cos
