from pathlib import Path
import sys
import unittest
import dataclasses
import os
import subprocess
from unittest import mock
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
import flax.linen as nn
import optax

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "pi0/src")]
from common import read_settings, build_config
from pi0_cluster_router.experiments.losses import (
    routing_statistics,
    effective_gram,
    pairwise_penalty,
)
from pi0_cluster_router.experiments.optimizer import GroupedAdamW
from pi0_cluster_router.experiments.model import Options
from openpi.models import lora


class ExperimentTests(unittest.TestCase):
    def test_metrics_writer_survives_wandb_init(self):
        import json
        import tempfile
        from types import SimpleNamespace
        import wandb
        from pi0_cluster_router.experiments.training import install

        delegated = mock.Mock()

        def init_wandb():
            wandb.log = delegated

        trainer = SimpleNamespace(init_wandb=init_wandb)
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(wandb, "log"),
        ):
            install(trainer, directory)
            trainer.init_wandb()
            wandb.log({"fm_loss": np.float32(0.25)}, step=50)
            row = json.loads(
                (Path(directory) / "reports/experiment_metrics.jsonl").read_text()
            )
            self.assertEqual(row, {"step": 50, "fm_loss": 0.25})
            delegated.assert_called_once()

    def test_analysis_delta_is_product_difference(self):
        from pi0_cluster_router.experiments.analyze_weights import (
            cross_gram,
            normalized,
        )

        rng = np.random.default_rng(9)
        a, a0 = [rng.normal(size=(2, 3, 2, 4, 2)) for _ in range(2)]
        b, b0 = [rng.normal(size=(2, 3, 2, 2, 5)) for _ in range(2)]
        cross = cross_gram(a, b, a0, b0)
        change = (
            cross_gram(a, b, a, b)
            + cross_gram(a0, b0, a0, b0)
            - cross
            - cross.swapaxes(-1, -2)
        )
        dense = (a @ b - a0 @ b0).reshape(2, 3, -1)
        np.testing.assert_allclose(
            change, np.einsum("lei,lfi->lef", dense, dense), rtol=1e-12
        )
        self.assertTrue(np.isnan(normalized(np.zeros((3, 3)))).all())

    def test_entropy_direction_and_gradient(self):
        uniform = jnp.zeros((4, 10, 8))
        sharp = uniform.at[..., 0].set(3.0)
        self.assertGreater(
            float(routing_statistics(uniform, 3)[1].mean()),
            float(routing_statistics(sharp, 3)[1].mean()),
        )
        grad = jax.grad(lambda x: routing_statistics(x, 3)[1].mean())(sharp)
        self.assertLess(float(grad[0, 0, 0]), 0.0)

    def test_group_collapse_is_not_hidden(self):
        # Opposite groups collapse on opposite experts; aggregate looks uniform.
        x = jnp.array([[[8.0, -8.0], [-8.0, 8.0]]] * 4)
        _, _, balance, importance, _ = routing_statistics(x, 1)
        self.assertGreater(float(balance), 0.9)
        self.assertAlmostEqual(
            float(2 * jnp.sum(jnp.mean(importance, axis=0) ** 2) - 1), 0.0, places=5
        )

    def test_low_rank_gram_and_gradient_equal_dense(self):
        rng = np.random.default_rng(2)
        a = jnp.array(rng.normal(size=(2, 3, 2, 4, 2)), dtype=jnp.float32)
        b = jnp.array(rng.normal(size=(2, 3, 2, 2, 5)), dtype=jnp.float32)
        dense = (a @ b).reshape(2, 3, -1)
        expected = jnp.einsum("lei,lfi->lef", dense, dense)
        np.testing.assert_allclose(effective_gram(a, b), expected, rtol=2e-6, atol=2e-5)
        np.testing.assert_allclose(
            jax.grad(lambda z: effective_gram(z, b).sum())(a),
            jax.grad(
                lambda z: jnp.einsum(
                    "lei,lfi->lef", (z @ b).reshape(2, 3, -1), (z @ b).reshape(2, 3, -1)
                ).sum()
            )(a),
            rtol=2e-5,
            atol=2e-5,
        )
        loss, cos = pairwise_penalty(
            jnp.repeat(a[:, :1], 3, axis=1), jnp.repeat(b[:, :1], 3, axis=1)
        )
        self.assertAlmostEqual(float(cos), 1.0, places=5)
        self.assertAlmostEqual(float(loss), 0.04, places=5)
        self.assertTrue(
            np.isfinite(
                jax.grad(lambda z: pairwise_penalty(z, b)[0])(jnp.zeros_like(a))
            ).all()
        )

    def test_disjoint_optimizer_rates_and_resume(self):
        params = nnx.State(
            {
                "lora_router_in": nnx.VariableState(nnx.Param, jnp.ones(3)),
                "lora_bank_a": nnx.VariableState(nnx.Param, jnp.ones(3)),
            }
        )
        grads = jax.tree.map(jnp.ones_like, params)
        for scale in (0.5, 1.0, 2.0):
            tx = GroupedAdamW(scale).create(lambda step: jnp.asarray(1e-3))
            state = tx.init(params)
            update, state = jax.jit(tx.update)(grads, state, params)
            np.testing.assert_allclose(
                update["lora_bank_a"].value,
                update["lora_router_in"].value * scale,
                rtol=1e-6,
            )
            update2, _ = tx.update(grads, state, optax.apply_updates(params, update))
            self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(update2)))

    def test_equal_group_rates_match_legacy_adamw(self):
        from openpi.training.optimizer import AdamW

        params = nnx.State(
            {
                "lora_router_in": nnx.VariableState(nnx.Param, jnp.ones(3)),
                "lora_a": nnx.VariableState(nnx.Param, jnp.ones(3) * 2),
            }
        )
        grads = jax.tree.map(lambda x: x * 0.7, params)
        schedule = lambda step: jnp.asarray(1e-3) / (step + 1)
        grouped, legacy = GroupedAdamW(1.0).create(schedule), AdamW().create(schedule)
        gs, ls = grouped.init(params), legacy.init(params)
        for _ in range(3):
            gu, gs = grouped.update(grads, gs, params)
            lu, ls = legacy.update(grads, ls, params)
            for a, b in zip(jax.tree.leaves(gu), jax.tree.leaves(lu)):
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)
            params = optax.apply_updates(params, gu)

    def test_no_residual_attention_and_ffn(self):
        cfg = lora.LoRAConfig(
            rank=2, alpha=2, expert_bank_size=3, expert_top_k=2, residual_enabled=False
        )
        x = jnp.ones((2, 4))
        routes = jnp.array([[0.6, 0.4, 0.0], [0.0, 0.4, 0.6]])
        layers = [
            (lora.Einsum((4, 4), lora_config=cfg), ("BD,DF->BF", x, routes)),
            (
                lora.FeedForward(features=4, hidden_dim=8, lora_config=cfg),
                (x, (routes, routes)),
            ),
        ]
        for layer, args in layers:
            variables = layer.init(jax.random.key(0), *args)
            keys = variables["params"]
            self.assertFalse(
                any(
                    "residual_scale" in k or k.endswith(("lora_a", "lora_b"))
                    for k in keys
                )
            )
            for k in keys:
                if "bank" in k:
                    keys[k] = jnp.ones_like(keys[k]) * 0.1
            out = layer.apply(variables, *args)
            grad = jax.grad(lambda p: jnp.sum(layer.apply({"params": p}, *args)))(keys)
            self.assertTrue(np.isfinite(out).all())
            self.assertTrue(
                any(np.any(np.asarray(v) != 0) for k, v in grad.items() if "bank" in k)
            )

    def test_full_model_parameter_contract(self):
        settings = read_settings(HERE / "config_ten_top8_baseline100_b32_s10000.json")
        old = build_config(settings, HERE / "runs/_test")
        self.assertTrue(old.model.lora_residual_enabled)
        settings["experiment"] = dataclasses.asdict(
            Options(variant="B", train_bank=True, lora_lr_scale=0.5)
        )
        cfg = build_config(settings, HERE / "runs/_test")
        model = nnx.eval_shape(cfg.model.create, jax.random.key(0))
        state = nnx.state(model)
        leaves = state.filter(cfg.trainable_filter)
        flat = list(leaves.flat_state().items())
        self.assertEqual(len(flat), 24)  # 20 bank tensors + 4 router tensors
        for path, value in flat:
            name = "/".join(map(str, path))
            self.assertTrue("lora_bank" in name or "lora_router" in name)
            self.assertFalse(nnx.filterlib.to_predicate(cfg.freeze_filter)(path, value))
        self.assertFalse(any("residual_scale" in str(p) for p in state.flat_state()))

    def test_frozen_pair_loss_rejected(self):
        with self.assertRaises(ValueError):
            Options(pairwise_weight=0.1)

    def test_tiny_real_pi0_forward_grad_update_and_restore(self):
        self._tiny_real_pi0_forward_grad_update_and_restore(("A",))

    def test_tiny_legacy_E(self):
        self._tiny_real_pi0_forward_grad_update_and_restore(("E",))

    def test_tiny_C_LR2(self):
        self._tiny_real_pi0_forward_grad_update_and_restore(("C_LR2",))

    def test_tiny_D_LR1(self):
        self._tiny_real_pi0_forward_grad_update_and_restore(("D_LR1",))

    def test_tiny_E_LR1(self):
        self._tiny_real_pi0_forward_grad_update_and_restore(("E_LR1",))

    def test_tiny_F8(self):
        self._tiny_real_pi0_forward_grad_update_and_restore(("F8",))

    def test_tiny_F32(self):
        self._tiny_real_pi0_forward_grad_update_and_restore(("F32",))

    def _tiny_real_pi0_forward_grad_update_and_restore(self, variants):
        # Production runs one model configuration per process. Isolate these
        # mocked architectures too: this environment's CPU XLA compiler can
        # abort when several different full training graphs share a process.
        # A child failure propagates; no test or JIT compilation is skipped.
        if os.environ.get("ROUTER_TINY_TEST_CHILD") != "1":
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    str(HERE / "experiments"),
                    "-p",
                    "test_experiments.py",
                    "-k",
                    self._testMethodName,
                    "-v",
                ],
                env={**os.environ, "ROUTER_TINY_TEST_CHILD": "1"},
                check=True,
            )
            return
        from openpi.models import gemma, siglip
        from openpi.models.pi0 import Pi0
        from openpi.training import utils
        from pi0_ee_five.train_compat import install_train_state_compat
        from pi0_cluster_router.experiments.training import train_step

        install_train_state_compat()

        class TinyVision(nn.Module):
            num_classes: int
            variant: str
            pool_type: str
            scan: bool
            dtype_mm: str

            @nn.compact
            def __call__(self, x, train=False):
                return nn.Dense(self.num_classes)(jnp.mean(x, axis=(1, 2)))[
                    :, None, :
                ], {}

        def tiny_config(variant):
            return gemma.Config(
                width=16,
                depth=2,
                mlp_dim=32,
                num_heads=2,
                num_kv_heads=1,
                head_dim=8,
                lora_configs={
                    "attn": lora.LoRAConfig(rank=2, alpha=2),
                    "ffn": lora.LoRAConfig(rank=2, alpha=2),
                },
            )

        settings = read_settings(HERE / "config_ten_top8_baseline100_b32_s10000.json")
        settings.update(router_hidden_dim=8)
        with (
            mock.patch.object(gemma, "get_config", side_effect=tiny_config),
            mock.patch.object(gemma, "PALIGEMMA_VOCAB_SIZE", 128),
            mock.patch.object(siglip, "Module", TinyVision),
        ):
            for variant in variants:
                teacher = variant in ("F8", "F32")
                bank_size = 32 if variant == "F32" else 8
                settings["clusters"] = list(range(bank_size))
                train_bank = variant not in ("A", "C_LR2")
                settings["experiment"] = dataclasses.asdict(
                    Options(
                        variant=variant,
                        train_bank=train_bank,
                        grouped_balance=variant != "A",
                        entropy_weight=0.001 if variant != "A" else 0.0,
                        pairwise_weight=0.001
                        if variant in ("E", "E_LR1", "F8", "F32")
                        else 0.0,
                        lora_lr_scale=2.0 if variant == "C_LR2" else 1.0,
                        matching_enabled=teacher,
                        matching_prompt_token_ids=((1, 1),) if teacher else (),
                        matching_prompt_token_mask=((True, True),) if teacher else (),
                        matching_prompt_expert_indices=(bank_size - 1,)
                        if teacher
                        else (),
                        matching_prompt_confidences=(1.0,) if teacher else (),
                    )
                )
                cfg = build_config(settings, HERE / "runs/_test")
                cfg = dataclasses.replace(
                    cfg,
                    model=dataclasses.replace(
                        cfg.model, action_horizon=2, max_token_len=2, dtype="float32"
                    ),
                )
                model = cfg.model.create(jax.random.key(1))
                # Real weight loader supplies nonzero historical A/B values.
                state = nnx.state(model)
                for path, value in state.flat_state().items():
                    if "lora_bank" in str(path):
                        value.value = jnp.full(value.value.shape, 0.05)
                nnx.update(model, state)
                obs = cfg.model.fake_obs(batch_size=2)
                obs = dataclasses.replace(
                    obs,
                    tokenized_prompt=jnp.ones((2, 2), dtype=jnp.int32),
                    tokenized_prompt_mask=jnp.ones((2, 2), dtype=bool),
                )
                actions = cfg.model.fake_act(batch_size=2)
                loss, metrics = model.compute_loss_with_metrics(
                    jax.random.key(2), obs, actions, train=False
                )
                self.assertTrue(np.isfinite(loss))
                if teacher:
                    self.assertEqual(float(metrics["matching_loss"]), 0.0)
                    self.assertEqual(float(metrics["matching_bias"]), 0.0)
                    _, early = model.compute_loss_with_metrics(
                        jax.random.key(2), obs, actions, train=True, step=0
                    )
                    self.assertEqual(float(early["matching_valid_fraction"]), 1.0)
                    self.assertGreater(float(early["matching_loss"]), 0.0)
                    late_loss, late = model.compute_loss_with_metrics(
                        jax.random.key(2), obs, actions, train=True, step=2000
                    )
                    self.assertEqual(float(late["matching_loss"]), 0.0)
                    self.assertEqual(float(late["matching_bias"]), 0.0)
                    guided_options = model.experiment_options
                    # Both closed-loop inference and post-ramp training must
                    # be identical to E with the same tensors and RNG.
                    guided_actions = model.sample_actions(
                        jax.random.key(4), obs, num_steps=2
                    )
                    model.experiment_options = dataclasses.replace(
                        guided_options, matching_enabled=False
                    )
                    plain_loss, _ = model.compute_loss_with_metrics(
                        jax.random.key(2), obs, actions, train=True, step=2000
                    )
                    plain_actions = model.sample_actions(
                        jax.random.key(4), obs, num_steps=2
                    )
                    np.testing.assert_allclose(late_loss, plain_loss, rtol=1e-6)
                    np.testing.assert_array_equal(guided_actions, plain_actions)
                    model.experiment_options = guided_options
                if variant == "A":
                    expected = Pi0.compute_loss(
                        model, jax.random.key(2), obs, actions, train=False
                    ).mean()
                    np.testing.assert_allclose(loss, expected, rtol=1e-6)
                modeldef, params = nnx.split(model)
                tx = cfg.optimizer.create(cfg.lr_schedule.create())
                state = utils.TrainState(
                    step=0,
                    params=params,
                    model_def=modeldef,
                    tx=tx,
                    opt_state=tx.init(params.filter(cfg.trainable_filter)),
                    ema_decay=None,
                )
                updated, info = jax.jit(
                    lambda rng, s, batch: train_step(cfg, rng, s, batch)
                )(jax.random.key(3), state, (obs, actions))
                self.assertEqual(int(updated.step), 1)
                self.assertTrue(np.isfinite(float(info["loss"])))
                frozen_before = params.filter(nnx.Not(cfg.trainable_filter))
                frozen_after = updated.params.filter(nnx.Not(cfg.trainable_filter))
                for a, b in zip(
                    jax.tree.leaves(frozen_before), jax.tree.leaves(frozen_after)
                ):
                    np.testing.assert_array_equal(a, b)
                restored = cfg.model.load(updated.params.to_pure_dict())
                tokens, mask, _ = restored.embed_prefix(obs)
                route = restored.compute_lora_routing(tokens, mask)
                self.assertEqual(route.shape, (2, 10, bank_size))
                self.assertTrue(np.isfinite(np.asarray(route)).all())


if __name__ == "__main__":
    unittest.main()
