"""Validate the merged ten-task EE dataset and compute exact shared normalization."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common import HERE, JOINT, TASKS, build_config, read_settings, repo_id, setup, write_json


def action_weights(length, horizon):
    weights = np.minimum(np.arange(1, length + 1, dtype=np.int64), horizon)
    weights[-1] += length * horizon - int(weights.sum())
    return weights


def prepare_merged_joint(settings):
    setup(settings)
    from openpi.shared import normalize
    from openpi.training import data_loader

    asset_id = repo_id(JOINT, settings)
    root = Path(settings['dataset_root']) / asset_id
    info_path = root / 'meta/info.json'
    manifest_path = root / 'meta/merge_manifest.json'
    if not info_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f'Merged ten-task dataset metadata is missing under {root}')
    info = json.loads(info_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    selected = manifest.get('specification', {}).get('selected_source_episodes', {})
    per_task = settings['episodes_per_task']
    expected_episodes = len(TASKS) * per_task
    if (manifest.get('status') != 'complete' or tuple(selected) != TASKS
            or any(len(selected[task]) != per_task for task in TASKS)):
        raise ValueError(f'Dataset must record {per_task} source episodes for each of the ten tasks')
    files = sorted(root.glob('data/chunk-*/*.parquet'))
    if (info.get('total_episodes') != expected_episodes
            or manifest.get('total_episodes') != expected_episodes or len(files) != expected_episodes):
        raise ValueError(f'Dataset must contain exactly {expected_episodes} episodes')

    sums = {key: np.zeros(32, np.float64) for key in ('state', 'actions')}
    squares = {key: np.zeros(32, np.float64) for key in sums}
    counts = {key: 0 for key in sums}
    fingerprint = hashlib.sha256(manifest_path.read_bytes())
    total = 0
    expected_images = {
        'observation.images.' + camera
        for camera in ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
    }
    for path in files:
        parquet = pq.ParquetFile(path)
        if not expected_images.issubset(parquet.schema_arrow.names):
            raise ValueError(f'{path}: three embedded camera columns are required')
        table = parquet.read(columns=['observation.state', 'action'])
        state = np.asarray(table['observation.state'].to_pylist(), dtype=np.float64)
        action = np.asarray(table['action'].to_pylist(), dtype=np.float64)
        if state.ndim != 2 or state.shape[1] != 16 or state.shape != action.shape or len(state) == 0:
            raise ValueError(f'{path}: expected nonempty [T,16] state/action')
        np.testing.assert_allclose(action[:-1], state[1:], atol=1e-6, rtol=0)
        for values in (state, action):
            if (not np.isfinite(values).all() or np.any(values[:, [7, 15]] < 0)
                    or np.any(values[:, [7, 15]] > 1)):
                raise ValueError(f'{path}: non-finite values or invalid grippers')
            for offset in (3, 11):
                np.testing.assert_allclose(
                    np.linalg.norm(values[:, offset:offset + 4], axis=1), 1, atol=1e-5
                )
        for key, values, weights in (
                ('state', state, np.ones(len(state))),
                ('actions', action, action_weights(len(action), settings['action_horizon']))):
            sums[key][:16] += (values * weights[:, None]).sum(axis=0)
            squares[key][:16] += (values ** 2 * weights[:, None]).sum(axis=0)
            counts[key] += int(weights.sum())
        fingerprint.update(state.tobytes())
        fingerprint.update(action.tobytes())
        total += len(state)
    if total != info.get('total_frames') or total != manifest.get('total_frames'):
        raise ValueError('Merged dataset frame count differs from metadata')

    stats = {}
    for key in sums:
        mean = sums[key] / counts[key]
        std = np.sqrt(np.maximum(0, squares[key] / counts[key] - mean ** 2))
        stats[key] = normalize.NormStats(mean=mean, std=std)
    cfg = build_config(JOINT, settings, HERE / 'runs/_preparation_only')
    destination = cfg.assets_dirs / asset_id
    provenance = {
        'training_mode': 'joint_merged_subset',
        'repo_id': asset_id,
        'tasks': list(TASKS),
        'episodes_per_task': per_task,
        'episodes': len(files),
        'frames': total,
        'sampling_seed': manifest['specification']['sampling_seed'],
        'selected_source_episodes': selected,
        'data_sha256': fingerprint.hexdigest(),
        'action_horizon': settings['action_horizon'],
        'normalization': 'shared population z-score; exact repeat-last action-window weighting',
        'state_count': counts['state'],
        'action_count': counts['actions'],
        'coordinate_frame': 'world; dual-arm xyz+wxyz+gripper; raw 16D padded to model 32D',
    }
    norm_path = destination / 'norm_stats.json'
    if norm_path.is_file():
        previous = json.loads((destination / 'provenance.json').read_text())
        if previous != provenance:
            raise ValueError('Ten-task normalization source changed; preserve the old assets first')
        saved = normalize.load(destination)
        for key in stats:
            np.testing.assert_allclose(saved[key].mean, stats[key].mean, atol=1e-10)
            np.testing.assert_allclose(saved[key].std, stats[key].std, atol=1e-10)
    else:
        normalize.save(destination, stats)
        write_json(destination / 'provenance.json', provenance)

    loader = data_loader.create_data_loader(cfg, num_batches=1, num_workers=0, shuffle=False)
    observation, actions = next(iter(loader))
    micro_batch = settings.get('micro_batch_size', settings['batch_size'])
    assert observation.state.shape == (micro_batch, 32)
    assert actions.shape == (micro_batch, settings['action_horizon'], 32)
    assert all(image.shape == (micro_batch, 224, 224, 3) for image in observation.images.values())
    assert all(np.asarray(mask).all() for mask in observation.image_masks.values())
    assert np.asarray(observation.tokenized_prompt_mask).any()
    assert np.isfinite(np.asarray(actions)).all()
    report = {
        **provenance,
        'effective_batch_size': settings['batch_size'],
        'micro_batch_size': micro_batch,
        'gradient_accumulation_steps': settings.get('gradient_accumulation_steps', 1),
        'optimizer_steps': settings['num_train_steps'],
        'equivalent_frame_passes': settings['num_train_steps'] * settings['batch_size'] / total,
        'loader_check': {
            'state': list(observation.state.shape),
            'actions': list(actions.shape),
            'three_camera_images': [micro_batch, 224, 224, 3],
            'language_tokenized': True,
        },
        'training_started': False,
    }
    write_json(HERE / 'reports' / f'baseline{expected_episodes}_preparation.json', report)
    print(
        f"Ten-task Baseline{expected_episodes} PASS: {len(TASKS)}x{per_task}={len(files)} episodes, {total} frames; "
        f"shared 32D normalization and loader checked; effective batch={settings['batch_size']}",
        flush=True,
    )
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--settings', type=Path)
    args = parser.parse_args()
    settings = read_settings(args.settings)
    setup(settings)
    if not (Path(settings['pretrained_params']) / '_METADATA').is_file():
        raise FileNotFoundError('The local pi0_base parameter checkpoint is missing')
    if settings.get('training_mode') != 'joint':
        raise ValueError('The ten-task pipeline only supports one merged joint model')
    prepare_merged_joint(settings)
