"""Offline effective expert delta and change-from-start similarity, in float64."""

import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "pi0/src")]
from common import read_settings, latest_checkpoint, setup, write_json


def cross_gram(a, b, c, d):
    count = a.shape[1]
    result = np.empty((a.shape[0], count, count), np.float64)
    for i in range(count):
        for j in range(count):
            v = (np.swapaxes(a[:, i], -1, -2) @ c[:, j]) * (
                b[:, i] @ np.swapaxes(d[:, j], -1, -2)
            )
            result[:, i, j] = v.sum(axis=tuple(range(1, v.ndim)))
    return result


def normalized(gram):
    diag = np.maximum(np.diagonal(gram, axis1=-2, axis2=-1), 0)
    denom = np.sqrt(diag[..., :, None] * diag[..., None, :])
    return np.divide(gram, denom, out=np.full_like(gram, np.nan), where=denom > 1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=5000)
    args = parser.parse_args()
    settings = read_settings(args.run_dir / "run_config.json")
    setup(settings)
    checkpoint = latest_checkpoint(args.run_dir, args.step, require_train_state=False)
    from openpi.models.model import restore_params
    import flax.traverse_util

    params = flax.traverse_util.flatten_dict(
        restore_params(checkpoint / "params", restore_type=np.ndarray), sep="/"
    )
    output = args.run_dir / "reports" / f"weights_{args.step}"
    output.mkdir(parents=True, exist_ok=True)
    grams = []
    changes = []
    reports = []
    with np.load(settings["bank_path"], allow_pickle=False) as bank:
        for group, key in enumerate(
            sorted(k for k in params if k.endswith("lora_bank_a"))
        ):
            # Match the reference dtype to the checkpoint (frozen banks may be bf16).
            a = np.asarray(params[key], np.float64)
            b = np.asarray(params[key[:-1] + "b"], np.float64)
            a0 = np.asarray(bank[key].astype(params[key].dtype), np.float64)
            b0 = np.asarray(
                bank[key[:-1] + "b"].astype(params[key[:-1] + "b"].dtype), np.float64
            )
            gram = cross_gram(a, b, a, b)
            start = cross_gram(a0, b0, a0, b0)
            cross = cross_gram(a, b, a0, b0)
            # (AB-A0B0) Gram includes both cross terms, never deltaA@deltaB.
            change = gram + start - cross - np.swapaxes(cross, -1, -2)
            # Cancellation roundoff should not invent directions for frozen experts.
            small = np.abs(change) < 1e-10 * np.maximum(np.max(np.abs(start)), 1e-20)
            change = np.where(small, 0.0, change)
            grams.append(gram.sum(axis=0))
            changes.append(change.sum(axis=0))
            for label, matrix in [
                ("effective", normalized(gram)),
                ("change_from_start", normalized(change)),
            ]:
                for layer, value in enumerate(matrix):
                    np.savetxt(
                        output / f"{label}_group{group:02d}_layer{layer:02d}.csv",
                        value,
                        delimiter=",",
                    )
            reports.append(
                {
                    "group": key,
                    "effective_norm": np.sqrt(
                        np.maximum(np.diag(grams[-1]), 0)
                    ).tolist(),
                    "change_norm": np.sqrt(
                        np.maximum(np.diag(changes[-1]), 0)
                    ).tolist(),
                }
            )
            print(f"Analyzed group {group + 1}/10", flush=True)
    if len(grams) != 10:
        raise ValueError("Expected ten historical A/B groups")
    matrices = {
        "effective": normalized(np.sum(grams, axis=0)),
        "change_from_start": normalized(np.sum(changes, axis=0)),
    }
    for label, matrix in matrices.items():
        np.savetxt(output / f"{label}_cosine.csv", matrix, delimiter=",")
    write_json(
        output / "summary.json",
        {
            "step": args.step,
            "cluster_order": settings["clusters"],
            "groups": reports,
            "interpretation": "change_from_start is relative to historical bank at new-task training start; NaN means undefined zero-norm direction",
        },
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, (label, matrix) in zip(axes, matrices.items()):
            im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
            ax.set_title(label)
            ax.set_xticks(range(len(settings["clusters"])), settings["clusters"])
            ax.set_yticks(range(len(settings["clusters"])), settings["clusters"])
        fig.colorbar(im, ax=axes)
        fig.savefig(output / "similarity.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
