"""Regression checks for the new teacher and server preparation path."""

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "pi0/src")]
from pi0_cluster_router.experiments import make_config
from pi0_cluster_router.experiments.build_all32_bank import build_all32
from pi0_cluster_router.experiments.matching import (
    add_teacher_bias,
    teacher_cross_entropy,
    teacher_ramp,
)
from pi0_cluster_router.experiments.model import Options
from prepare import build_bank, validate_reusable_bank


class MatchingSetupTests(unittest.TestCase):
    def test_c_learning_rate_variants_are_independent(self):
        expected = {
            "C_LR2": (1e-5, 2.0),
            "C_LR2_ROUTER2": (2e-5, 1.0),
            "C_LR4": (1e-5, 4.0),
            "C_LR4_ROUTER2": (2e-5, 2.0),
        }
        self.assertEqual(make_config.LR_VARIANTS, expected)
        for variant, (_, lora_scale) in expected.items():
            options = Options(
                variant=variant,
                entropy_weight=1e-3,
                grouped_balance=True,
                lora_lr_scale=lora_scale,
            )
            self.assertEqual(options.lora_lr_scale, lora_scale)

    def test_queue_order_and_failure_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copy2(
                HERE / "experiments/run_lr_matching_queue.sh", root / "queue.sh"
            )
            (root / "generated").mkdir()
            for variant in ("C_LR2", "D_LR1", "E_LR1", "F8", "F32"):
                (root / "generated" / f"{variant}.json").write_text("{}")
            env = {
                **os.environ,
                "LOG_DIR": str(root / "logs"),
                "DRY_RUN": "1",
                "GPU_FIRST": "0",
                "GPU_SECOND": "1",
            }
            run = subprocess.run(
                ["bash", str(root / "queue.sh")],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            for variant in ("C_LR2", "D_LR1", "E_LR1", "F8"):
                self.assertLess(
                    run.stdout.index(f"finished {variant}"),
                    run.stdout.index("start F32"),
                )
            self.assertIn("start F32 on GPU 0,1 (FSDP=2)", run.stdout)
            (root / "run.sh").write_text('#!/bin/bash\n[[ "$VARIANT" != F8 ]]\n')
            run = subprocess.run(
                ["bash", str(root / "queue.sh")],
                env={**env, "DRY_RUN": "0"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertNotIn("start F32", run.stdout)

    def test_teacher_ramp_bias_and_gradient(self):
        logits = jnp.zeros((3, 10, 8))
        targets = jnp.array([7, -1, 99])
        confidence = jnp.ones(3)
        early = add_teacher_bias(logits, targets, confidence, 0, 2000, np.log(2))
        np.testing.assert_allclose(early[0, :, 7], np.log(2), rtol=1e-6)
        np.testing.assert_array_equal(early[1:], logits[1:])
        np.testing.assert_array_equal(
            add_teacher_bias(logits, targets, confidence, 2000, 2000, 1), logits
        )
        self.assertEqual(float(teacher_ramp(0, 0)), 0)
        self.assertEqual(float(teacher_ramp(1000, 2000)), 0.5)
        gradient = jax.grad(lambda x: teacher_cross_entropy(x, targets, confidence))(
            logits
        )
        self.assertTrue(np.all(np.asarray(gradient[0, :, 7]) < 0))
        np.testing.assert_array_equal(gradient[1:], 0)

    def test_options_json_round_trip_and_invalid_tables(self):
        values = {
            "variant": "F8",
            "train_bank": True,
            "matching_enabled": True,
            "matching_prompt_token_ids": [[1, 2]],
            "matching_prompt_token_mask": [[True, True]],
            "matching_prompt_expert_indices": [1],
            "matching_prompt_confidences": [1.0],
        }
        options = Options(**values)
        self.assertEqual(
            options, Options(**json.loads(json.dumps(dataclasses.asdict(options))))
        )
        hash(options)
        for update in (
            {"matching_prompt_confidences": [float("nan")]},
            {"matching_prompt_expert_indices": []},
            {"matching_prompt_token_mask": [[True]]},
            {"lora_lr_scale": float("inf")},
        ):
            with self.assertRaises(ValueError):
                Options(**{**values, **update})

    def test_matching_uses_affinity_and_bank_order(self):
        # Cluster counts and a stale rank column must not override affinity.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranking.csv"
            path.write_text(
                "task,rank,cluster_id,vector_affinity_score\na,1,3,0.1\na,2,4,0.8\n"
            )
            with (
                mock.patch.object(
                    make_config, "_episode_prompts", return_value=[("prompt", "a")]
                ),
                mock.patch("openpi.models.tokenizer.PaligemmaTokenizer") as tokenizer,
            ):
                tokenizer.return_value.tokenize.return_value = (
                    np.array([1, 2]),
                    np.array([True, True]),
                )
                table = make_config._matching_tables({"tasks": ["a"]}, [4, 3], path)
                self.assertEqual(table["matching_prompt_expert_indices"], [0])
                self.assertEqual(table["matching_task_to_cluster"], {"a": 4})
                self.assertEqual(table["matching_prompt_confidences"], [1.0])

    def test_conflicting_truncated_prompts_and_incomplete_rankings_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranking.csv"
            path.write_text(
                "task,rank,cluster_id,vector_affinity_score\na,1,3,0.8\na,2,4,0.1\nb,1,4,0.9\nb,2,3,0.1\n"
            )
            with (
                mock.patch.object(
                    make_config,
                    "_episode_prompts",
                    return_value=[("one", "a"), ("two", "b")],
                ),
                mock.patch("openpi.models.tokenizer.PaligemmaTokenizer") as tokenizer,
            ):
                tokenizer.return_value.tokenize.return_value = (
                    np.array([1, 2]),
                    np.array([True, True]),
                )
                with self.assertRaisesRegex(ValueError, "conflicting"):
                    make_config._matching_tables({"tasks": ["a", "b"]}, [3, 4], path)
                with self.assertRaisesRegex(ValueError, "each candidate"):
                    make_config._matching_tables({"tasks": ["a", "b"]}, [3, 4, 5], path)

    def test_all32_builder_keeps_original_eight_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order = [4, 23, 25, 8, 3, 6, 31, 19]
            modules = {}
            for cluster in range(32):
                arrays = {
                    f"params/group{g}/lora_{side}": np.full(
                        (18, 2, 2), cluster + 1, np.float32
                    )
                    for g in range(10)
                    for side in ("a", "b")
                }
                modules[cluster] = root / f"cluster_{cluster:02d}_pi0_ee_lora.npz"
                np.savez(modules[cluster], **arrays)
            settings = {
                "clusters": order,
                "bank_path": str(root / "reference.npz"),
                "bank_metadata": str(root / "reference.json"),
                "router_top_k": 3,
            }
            build_bank([modules[k] for k in order], settings, {})
            initial_bytes = Path(settings["bank_path"]).read_bytes()
            added = {k: path for k, path in modules.items() if k not in order}
            meta = build_all32(
                settings["bank_path"], settings["bank_metadata"], added, root / "all32"
            )
            self.assertEqual(meta["cluster_order"], list(range(32)))
            self.assertEqual(Path(settings["bank_path"]).read_bytes(), initial_bytes)
            with np.load(root / "all32.npz") as bank:
                for key in bank.files:
                    for cluster in range(32):
                        np.testing.assert_array_equal(
                            bank[key][:, cluster], cluster + 1
                        )
            validate_reusable_bank(
                {
                    "clusters": list(range(32)),
                    "bank_path": str(root / "all32.npz"),
                    "bank_metadata": str(root / "all32.json"),
                    "router_top_k": 3,
                }
            )
            with self.assertRaises(FileExistsError):
                build_all32(
                    settings["bank_path"],
                    settings["bank_metadata"],
                    added,
                    root / "all32",
                )
            with self.assertRaises(ValueError):
                build_all32(
                    settings["bank_path"],
                    settings["bank_metadata"],
                    {},
                    root / "missing",
                )


if __name__ == "__main__":
    unittest.main()
