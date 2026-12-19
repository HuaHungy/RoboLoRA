"""Build F32 without modifying any existing bank or extracted LoRA module.

Keep the original F8 experts byte-for-byte, and add the remaining 24 trained
clusters from portable modules or completed training summaries.
"""

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from common import setup, write_json
from prepare import bank_key, pair_count, validate_reusable_bank


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_all32(
    reference_bank, reference_metadata, modules, output_prefix, checkpoints=None
):
    reference_bank, reference_metadata = Path(reference_bank), Path(reference_metadata)
    output_prefix = Path(output_prefix)
    bank_path = output_prefix.with_suffix(".npz")
    metadata_path = output_prefix.with_suffix(".json")
    if bank_path.exists() or metadata_path.exists():
        raise FileExistsError(
            f"Choose a new output prefix; bank files already exist: {output_prefix}"
        )
    reference = json.loads(reference_metadata.read_text())
    order = reference["cluster_order"]
    if len(order) != 8 or len(set(order)) != 8 or not set(order) <= set(range(32)):
        raise ValueError("Reference bank must contain 8 distinct cluster IDs in 0..31")
    validate_reusable_bank(
        {
            "bank_path": str(reference_bank),
            "bank_metadata": str(reference_metadata),
            "clusters": order,
            "router_top_k": 3,
        }
    )
    required = set(range(32)) - set(order)
    if set(modules) != required:
        raise ValueError(
            f"Expected exactly the remaining 24 modules; missing: {sorted(required - set(modules))}"
        )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".build-all32-", dir=output_prefix.parent
    ) as scratch:
        temporary = Path(scratch) / "bank.npz"
        sources, key_maps = {}, {}
        try:
            for cluster, path in modules.items():
                source = np.load(path, allow_pickle=True)
                sources[cluster] = source
                keys = [key for key in source.files if key != "__metadata__"]
                if len(keys) != 20 or pair_count(keys) != 10:
                    raise ValueError(f"Cluster {cluster} does not contain 10 A/B pairs")
                key_maps[cluster] = {bank_key(key): key for key in keys}
                if "__metadata__" in source.files:
                    provenance = json.loads(str(source["__metadata__"][0]))
                    if provenance.get("task_name") != f"cluster_{cluster:02d}":
                        raise ValueError(f"Module cluster identity mismatch: {path}")
            bank_shapes, source_shapes = {}, {}
            with (
                np.load(reference_bank, allow_pickle=False) as base,
                zipfile.ZipFile(
                    temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True
                ) as archive,
            ):
                if len(base.files) != 20 or any(
                    set(keys) != set(base.files) for keys in key_maps.values()
                ):
                    raise ValueError(
                        "Reference and added experts have different parameter keys"
                    )
                # Stream one parameter leaf at a time, rather than hold all
                # 32 experts (~6.4 GB) and their stacked copies in RAM.
                for key in sorted(base.files):
                    original = base[key]
                    if original.shape[:2] != (18, 8):
                        raise ValueError(
                            f"Unexpected reference bank shape: {key}: {original.shape}"
                        )
                    value = np.empty(
                        (18, 32, *original.shape[2:]), dtype=original.dtype
                    )
                    for index, cluster in enumerate(order):
                        value[:, cluster] = original[:, index]
                    shape = (18, *original.shape[2:])
                    for cluster, source in sources.items():
                        leaf = source[key_maps[cluster][key]]
                        if leaf.shape != shape or leaf.dtype != original.dtype:
                            raise ValueError(
                                f"Shape/dtype mismatch for cluster {cluster}: {key}"
                            )
                        value[:, cluster] = leaf
                    if not np.isfinite(value).all():
                        raise ValueError(f"Non-finite LoRA weights: {key}")
                    with archive.open(key + ".npy", "w", force_zip64=True) as member:
                        np.lib.format.write_array(member, value, allow_pickle=False)
                    bank_shapes[key] = list(value.shape)
                    source_shapes[key.replace("lora_bank_", "lora_")] = list(shape)
                    del value, original
            metadata = {
                **{
                    key: reference[key]
                    for key in (
                        "format",
                        "source_leaves_per_expert",
                        "source_ab_pairs_per_expert",
                        "router_groups",
                        "top_k",
                        "composition",
                    )
                },
                "transformer_blocks_per_leaf": 18,
                "cluster_order": list(range(32)),
                "num_experts": 32,
                "bank_shapes": bank_shapes,
                "source_shapes": source_shapes,
                "module_paths": {
                    str(k): str(Path(v).resolve()) for k, v in modules.items()
                },
                "module_sha256": {str(k): sha256(v) for k, v in modules.items()},
                "checkpoints": checkpoints or {},
                "reference_bank": str(reference_bank.resolve()),
                "reference_bank_sha256": reference["sha256"],
                "reference_clusters_preserved": order,
                "sha256": sha256(temporary),
                "bytes": temporary.stat().st_size,
            }
            temporary.replace(bank_path)
            write_json(metadata_path, metadata)
            return metadata
        finally:
            for source in sources.values():
                source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-bank", required=True, type=Path)
    parser.add_argument("--reference-metadata", required=True, type=Path)
    parser.add_argument("--output-prefix", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--modules-dir",
        type=Path,
        help="Directory containing cluster_XX_pi0_ee_lora.npz modules",
    )
    source.add_argument(
        "--training-summary",
        action="append",
        type=Path,
        help="Completed training_summary.json (repeat for multiple runs)",
    )
    args = parser.parse_args()
    order = json.loads(args.reference_metadata.read_text())["cluster_order"]
    required = sorted(set(range(32)) - set(order))
    if args.modules_dir:
        modules = {
            k: args.modules_dir / f"cluster_{k:02d}_pi0_ee_lora.npz" for k in required
        }
        build_all32(
            args.reference_bank, args.reference_metadata, modules, args.output_prefix
        )
    else:
        checkpoints = {}
        for path in args.training_summary:
            summary = json.loads(path.read_text())
            if not summary.get("all_configured_clusters_complete"):
                raise ValueError(f"Training incomplete: {path}")
            for key, value in summary["completed_checkpoints"].items():
                cluster = int(key)
                if cluster not in required:
                    continue
                checkpoint = (
                    path.resolve().parent / Path(value).expanduser()
                ).resolve()
                if cluster in checkpoints and checkpoints[cluster] != checkpoint:
                    raise ValueError(f"Conflicting checkpoints for cluster {cluster}")
                if not (checkpoint / "_CHECKPOINT_METADATA").is_file():
                    raise FileNotFoundError(checkpoint)
                checkpoints[cluster] = checkpoint
        if set(checkpoints) != set(required):
            raise ValueError(
                f"Missing clusters in summaries: {sorted(set(required) - set(checkpoints))}"
            )
        setup({"dataset_root": str(HERE.parents[2] / "data_clustering/data/merged")})
        sys.path.insert(0, str(HERE.parents[2] / "LoRAHub-JAX"))
        from vla_lorahub.checkpoint_utils import extract_lora_from_checkpoint

        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".extract-all32-", dir=args.output_prefix.parent
        ) as scratch:
            modules = {}
            for cluster in required:
                output = Path(scratch) / f"cluster_{cluster:02d}_pi0_ee_lora.npz"
                extract_lora_from_checkpoint(
                    str(checkpoints[cluster]),
                    str(output),
                    task_name=f"cluster_{cluster:02d}",
                )
                modules[cluster] = output
            build_all32(
                args.reference_bank,
                args.reference_metadata,
                modules,
                args.output_prefix,
                {str(k): str(v) for k, v in checkpoints.items()},
            )
    print(args.output_prefix.with_suffix(".npz"))
    print(args.output_prefix.with_suffix(".json"))


if __name__ == "__main__":
    main()
