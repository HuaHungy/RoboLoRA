"""Extract configured cluster LoRAs, build the routed bank, and stage assets."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from common import HERE, build_config, read_settings, setup, write_json


def bank_key(source_key):
    key = source_key[7:] if source_key.startswith("params/") else source_key
    if key.endswith("/value"):
        key = key[:-6]
    if "lora_a" in key:
        return key.replace("lora_a", "lora_bank_a")
    if "lora_b" in key:
        return key.replace("lora_b", "lora_bank_b")
    raise ValueError(f"Not a LoRA A/B key: {source_key}")


def pair_count(keys):
    normalized = {key[7:] if key.startswith("params/") else key for key in keys}
    a_keys = {key for key in normalized if "lora_a" in key}
    for key in a_keys:
        if key.replace("lora_a", "lora_b") not in normalized:
            raise ValueError(f"Missing B partner for {key}")
    if len(normalized) != 2 * len(a_keys):
        raise ValueError("LoRA module contains unpaired leaves")
    return len(a_keys)


def reusable_module(path, checkpoint, cluster):
    """Reuse a portable LoRA only when its checkpoint provenance and contract match."""
    path = Path(path)
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=True) as module:
            keys = [key for key in module.files if key != "__metadata__"]
            if len(keys) != 20 or pair_count(keys) != 10 or "__metadata__" not in module.files:
                return False
            metadata = json.loads(str(module["__metadata__"][0]))
        return (Path(metadata.get("checkpoint_dir", "")).resolve() == Path(checkpoint).resolve()
                and metadata.get("task_name") == f"cluster_{cluster:02d}"
                and metadata.get("num_lora_params") == 20)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def extract_modules(settings):
    repo_root = HERE.parents[2]
    sys.path.insert(0, str(repo_root / "LoRAHub-JAX"))
    from vla_lorahub.checkpoint_utils import extract_lora_from_checkpoint

    required = set(settings["clusters"])
    checkpoints = {}
    for value in settings["cluster_training_summaries"]:
        summary_path = Path(value)
        summary = json.loads(summary_path.read_text())
        if not summary.get("all_configured_clusters_complete"):
            raise ValueError(f"Cluster training is not complete: {summary_path}")
        for cluster, checkpoint in summary.get("completed_checkpoints", {}).items():
            cluster = int(cluster)
            if cluster not in required:
                continue
            if str(cluster) in checkpoints and checkpoints[str(cluster)] != checkpoint:
                raise ValueError(f"Conflicting checkpoints for cluster {cluster}")
            checkpoints[str(cluster)] = checkpoint
    if set(map(int, checkpoints)) != required:
        missing = sorted(required - set(map(int, checkpoints)))
        raise ValueError(f"Training summaries are missing configured clusters: {missing}")

    module_dir = repo_root / "LoRAHub-JAX/lora_modules/clusters"
    module_dir.mkdir(parents=True, exist_ok=True)
    module_paths = []
    for cluster in settings["clusters"]:
        checkpoint = Path(checkpoints[str(cluster)])
        if not (checkpoint / "_CHECKPOINT_METADATA").is_file():
            raise FileNotFoundError(f"Incomplete cluster checkpoint: {checkpoint}")
        output = module_dir / f"cluster_{cluster:02d}_pi0_ee_lora.npz"
        if reusable_module(output, checkpoint, cluster):
            print(f"Cluster {cluster:02d}: verified and reused {output}", flush=True)
        else:
            extracted = extract_lora_from_checkpoint(
                str(checkpoint), str(output), task_name=f"cluster_{cluster:02d}")
            if len(extracted) != 20 or pair_count(extracted) != 10:
                raise ValueError(f"Cluster {cluster:02d} is not a 20-leaf/10-pair LoRA")
            del extracted
            gc.collect()
        module_paths.append(output)
    return module_paths, checkpoints


def build_bank(module_paths, settings, checkpoints):
    modules = [np.load(path, allow_pickle=True) for path in module_paths]
    try:
        key_sets = [{key for key in module.files if key != "__metadata__"} for module in modules]
        if any(keys != key_sets[0] for keys in key_sets[1:]):
            raise ValueError("The LoRA modules do not share identical parameter keys")
        if len(key_sets[0]) != 20 or pair_count(key_sets[0]) != 10:
            raise ValueError("Expert modules must contain exactly 10 A/B pairs")
        bank = {}
        source_shapes = {}
        for key in sorted(key_sets[0]):
            values = [np.asarray(module[key]) for module in modules]
            if any(value.shape != values[0].shape for value in values[1:]):
                raise ValueError(f"Expert shape mismatch: {key}")
            if values[0].shape[0] != 18:
                raise ValueError(f"Expected the leading 18 Transformer blocks: {key}")
            # Source [block,...] -> bank [block,expert,...], matching Linen scan.
            bank[bank_key(key)] = np.stack(values, axis=1)
            source_shapes[key] = list(values[0].shape)

        bank_path = Path(settings["bank_path"])
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = bank_path.with_suffix(".tmp.npz")
        np.savez(temporary, **bank)
        temporary.replace(bank_path)
        digest = hashlib.sha256()
        with bank_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        metadata = {
            "format": "pi0_topk_routed_lora_bank_v1",
            "cluster_order": list(settings["clusters"]),
            "num_experts": len(settings["clusters"]),
            "source_leaves_per_expert": 20,
            "source_ab_pairs_per_expert": 10,
            "transformer_blocks_per_leaf": 18,
            "router_groups": 10,
            "top_k": settings["router_top_k"],
            "composition": "sum_k w_k A_k B_k; exactly equivalent to sqrt(w) rank concatenation",
            "module_paths": [str(path) for path in module_paths],
            "checkpoints": checkpoints,
            "source_shapes": source_shapes,
            "bank_shapes": {key: list(value.shape) for key, value in bank.items()},
            "sha256": digest.hexdigest(),
            "bytes": bank_path.stat().st_size,
        }
        write_json(settings["bank_metadata"], metadata)
        return metadata
    finally:
        for module in modules:
            module.close()


def stage_assets(settings):
    source = Path(settings["source_joint_assets"])
    destination = (Path(settings["assets_root"]) / settings["config_name"]
                   / settings["joint_repo"])
    if not (source / "norm_stats.json").is_file():
        raise FileNotFoundError(f"Missing joint-task normalization assets: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("norm_stats.json", "provenance.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)
    return destination


def validate_reusable_bank(settings):
    """Reject stale, truncated, or differently ordered packaged expert banks."""
    bank_path = Path(settings["bank_path"])
    metadata_path = Path(settings["bank_metadata"])
    if not bank_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Reusable bank or its metadata is missing")
    metadata = json.loads(metadata_path.read_text())
    expected = {
        "format": "pi0_topk_routed_lora_bank_v1",
        "cluster_order": list(settings["clusters"]),
        "num_experts": len(settings["clusters"]),
        "source_leaves_per_expert": 20,
        "source_ab_pairs_per_expert": 10,
        "router_groups": 10,
        "top_k": settings["router_top_k"],
        "bytes": bank_path.stat().st_size,
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items() if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Reusable bank metadata does not match this run: {mismatches}")
    digest = hashlib.sha256()
    with bank_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != metadata.get("sha256"):
        raise ValueError("Reusable bank SHA256 differs from its metadata")
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--reuse-bank", action="store_true")
    args = parser.parse_args()
    settings = read_settings(args.settings)
    setup(settings)
    if args.reuse_bank:
        metadata = validate_reusable_bank(settings)
    else:
        module_paths, checkpoints = extract_modules(settings)
        metadata = build_bank(module_paths, settings, checkpoints)
    if settings.get('experiment_bank_sha256') and metadata['sha256'] != settings['experiment_bank_sha256']:
        raise ValueError('Expert bank differs from the one pinned when creating this experiment')
    assets = stage_assets(settings)

    # Ensure configured shapes and frozen/trainable scopes are valid before GPU use.
    cfg = build_config(settings, HERE / "runs/_prepare_only")
    if cfg.assets_dirs / settings["joint_repo"] != assets:
        raise RuntimeError("Normalization assets were staged under the wrong config directory")
    report = {
        "status": "ready",
        "bank_path": settings["bank_path"],
        "bank_sha256": metadata["sha256"],
        "bank_bytes": metadata["bytes"],
        "cluster_order": list(settings["clusters"]),
        "top_k": settings["router_top_k"],
        "router_groups": 10,
        "joint_assets": str(assets),
        "training_started": False,
    }
    write_json(HERE / "reports/preparation.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
