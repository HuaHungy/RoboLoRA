"""Replay a demonstration episode's observations; save group-wise router changes.

This is teacher-forced observation analysis, not a closed-loop success-rate test.
"""

import argparse
import dataclasses
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "pi0/src")]
from common import read_settings, setup, build_config, latest_checkpoint, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=5000)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    if args.episode < 0 or args.stride < 1:
        parser.error("Invalid episode or stride")
    settings = read_settings(args.run_dir / "run_config.json")
    setup(settings)
    checkpoint = latest_checkpoint(args.run_dir, args.step, require_train_state=False)
    cfg = build_config(settings, args.run_dir)
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_lib
    from openpi.shared import normalize
    from openpi.training import data_loader

    data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)
    data_cfg = dataclasses.replace(
        data_cfg,
        norm_stats=normalize.load(checkpoint / "assets" / settings["joint_repo"]),
    )
    dataset = data_loader.create_dataset(data_cfg, cfg.model)
    transformed = data_loader.transform_dataset(dataset, data_cfg)
    root = Path(settings["dataset_root"]) / settings["joint_repo"]
    episodes = [
        json.loads(l)
        for l in (root / "meta/episodes.jsonl").read_text().splitlines()
        if l.strip()
    ]
    start = 0
    for episode in episodes:
        if episode["episode_index"] == args.episode:
            break
        start += episode["length"]
    else:
        raise ValueError("Episode not found")
    model = cfg.model.load(
        model_lib.restore_params(checkpoint / "params", dtype=jnp.bfloat16)
    )
    model.eval()

    def route(model, obs):
        obs = model_lib.preprocess_observation(None, obs, train=False)
        tokens, mask, _ = model.embed_prefix(obs)
        return model.compute_lora_routing(tokens, mask)

    import flax.nnx as nnx

    routing = nnx.jit(route)
    records = []
    for frame in range(0, episode["length"], args.stride):
        item = transformed[start + frame]
        obs = model_lib.Observation.from_dict(
            jax.tree.map(lambda x: jnp.asarray(x)[None], item)
        )
        weights = np.asarray(routing(model, obs))[0]
        top = np.argsort(-weights, axis=-1)[:, : settings["router_top_k"]]
        records.append(
            {
                "frame": frame,
                "weights": weights.tolist(),
                "expert_indices": top.tolist(),
                "cluster_ids": np.asarray(settings["clusters"])[top].tolist(),
            }
        )
    output = args.run_dir / "reports" / f"routes_step{args.step}_episode{args.episode}"
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "trace.json",
        {
            "episode": episode,
            "stride": args.stride,
            "cluster_order": settings["clusters"],
            "mode": "recorded demonstration observations, not a closed-loop rollout",
            "records": records,
        },
    )
    if len(records) > 1:
        top = np.array([r["expert_indices"] for r in records])
        top.sort(axis=-1)
        print(
            "Mean group Top-K set switch rate:",
            np.any(top[1:] != top[:-1], axis=-1).mean(),
        )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        weights = np.array([r["weights"] for r in records])
        fig, axes = plt.subplots(5, 2, figsize=(16, 13))
        for g, ax in enumerate(axes.flat):
            ax.imshow(
                weights[:, g].T, aspect="auto", vmin=0, vmax=1, origin="lower"
            )
            ax.set_title(f"Group {g}")
            ax.set_xlabel(f"Observation index (stride={args.stride})")
            ax.set_yticks(range(len(settings["clusters"])), settings["clusters"])
        fig.tight_layout()
        fig.savefig(output / "routes.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    print(output)


if __name__ == "__main__":
    main()
