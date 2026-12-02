"""Use RoboTwin's native expert-filtered evaluator with the new EE policy."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from time import monotonic

from common import HERE, ROBOTWIN, TASKS, latest_checkpoint, load_module, model_key, repo_id, setup, write_json


class SeedSearchLimit(BaseException):
    """Stop the native retry loop even though it catches ordinary exceptions."""


def _run_fixed_episodes(env, args, model, fixtures):
    """Replay an exact seed/instruction list without a second expert filter."""
    from pi0_ee_ten.deploy_policy import eval as policy_eval, reset_model

    successes = 0
    for episode_index, fixture in enumerate(fixtures):
        env.setup_demo(
            now_ep_num=episode_index,
            seed=int(fixture['seed']),
            is_test=True,
            **args,
        )
        env.set_instruction(instruction=str(fixture['instruction']))
        video_process = None
        if env.eval_video_path is not None:
            video_process = subprocess.Popen(
                [
                    'ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo',
                    '-pixel_format', 'rgb24', '-video_size',
                    f"{args['head_camera_w']}x{args['head_camera_h']}",
                    '-framerate', '10', '-i', '-', '-pix_fmt', 'yuv420p',
                    '-vcodec', 'libx264', '-crf', '23',
                    str(Path(env.eval_video_path) / f'episode{episode_index}.mp4'),
                ],
                stdin=subprocess.PIPE,
            )
            env._set_eval_video_ffmpeg(video_process)
        reset_model(model)
        try:
            while env.take_action_cnt < env.step_lim:
                policy_eval(env, model, env.get_obs())
                if env.eval_success:
                    break
        finally:
            if video_process is not None:
                env._del_eval_video_ffmpeg()
        successes += int(env.eval_success)
        print(
            f"fixed episode {episode_index + 1}/{len(fixtures)}: "
            f"seed={fixture['seed']} success={bool(env.eval_success)} "
            f"actions={env.take_action_cnt}",
            flush=True,
        )
        env.close_env(clear_cache=((episode_index + 2) % args['clear_cache_freq'] == 0))
        env.test_num = episode_index + 1
    return successes


def _timing_summary(model, env):
    policy = model.timing_summary()
    planning = dict(getattr(env, 'ee_planning_metrics', {}))
    count = int(planning.get('planning_actions', 0))
    if count:
        planning['mean_planning_wall_seconds'] = planning['planning_wall_seconds'] / count
        planning['left_failure_rate'] = planning['left_failures'] / count
        planning['right_failure_rate'] = planning['right_failures'] / count
    arm_calls = int(planning.get('solver_arm_calls', 0))
    if arm_calls:
        planning['fast_ik_success_rate'] = planning.get('fast_ik_successes', 0) / arm_calls
        planning['motiongen_fallback_rate'] = planning.get('motiongen_fallbacks', 0) / arm_calls
    return {'policy': policy, 'ee_planning': planning}


def run(task, run_dir, episodes, seed, checkpoint_step=None, video=True, restart_incomplete=False,
        output_tag=None, fixed_episodes_path=None, allow_fixed_video=False):
    settings = json.loads((run_dir / 'run_config.json').read_text())
    setup(settings)
    checkpoint = latest_checkpoint(
        run_dir, model_key(settings, task), checkpoint_step, require_train_state=False
    )
    suffix = f'_{output_tag}' if output_tag else ''
    destination = run_dir / 'evaluations' / task / f'step_{checkpoint.name}_seed_{seed}_n{episodes}{suffix}'
    if destination.exists():
        if restart_incomplete and not (destination / 'result.json').exists():
            archived = destination.with_name(destination.name + datetime.now().strftime('_interrupted_%Y%m%d_%H%M%S_%f'))
            destination.rename(archived)
            print(f'Preserved interrupted evaluation at {archived}; restarting this evaluation', flush=True)
        else:
            raise FileExistsError(f'Evaluation output exists: {destination}; use a different evaluation seed or episode count')
    destination.mkdir(parents=True)
    os.chdir(ROBOTWIN)
    for path in (ROBOTWIN, ROBOTWIN / 'policy', ROBOTWIN / 'script', ROBOTWIN / 'description/utils'):
        sys.path.insert(0, str(path))
    import numpy as np
    import yaml
    import jax
    if not any(d.platform == 'gpu' for d in jax.devices()):
        raise RuntimeError('JAX GPU is required for pi0 evaluation')
    native = load_module('pi0_ee_native_evaluator', ROBOTWIN / 'script/eval_policy.py')
    from pi0_ee_ten.deploy_policy import get_model

    args = yaml.safe_load((ROBOTWIN / 'task_config' / f"{settings['task_config']}.yml").read_text())
    args.update(task_name=task, task_config=settings['task_config'], policy_name='pi0_ee_ten',
                ckpt_setting=run_dir.name, render_freq=0, eval_mode=True, eval_video_log=video,
                collect_data=False)
    args['data_type'].update(rgb=True, endpose=True)
    args['camera'].update(collect_head_camera=True, collect_wrist_camera=True)
    embodiment = args['embodiment']
    if embodiment != ['aloha-agilex']:
        raise ValueError('The prepared 16D datasets require the demo_aloha dual-arm embodiment')
    mapping = yaml.safe_load((ROBOTWIN / 'task_config/_embodiment_config.yml').read_text())
    robot_file = mapping[embodiment[0]]['file_path']
    args.update(left_robot_file=robot_file, right_robot_file=robot_file, dual_arm_embodied=True,
                left_embodiment_config=native.get_embodiment_config(robot_file),
                right_embodiment_config=native.get_embodiment_config(robot_file))
    camera = native.get_camera_config(args['camera']['head_camera_type'])
    args.update(head_camera_h=camera['h'], head_camera_w=camera['w'])
    if video:
        args['eval_video_save_dir'] = destination
    np.random.seed(seed); random.seed(seed)
    env = native.class_decorator(task)
    env.fast_eval_no_render = not video
    model = get_model({'task_name': task, 'run_dir': str(run_dir), 'checkpoint': str(checkpoint)})
    records, attempted_seeds = [], set()
    active = {'seed': None, 'instruction': None}
    original_setup, original_instruction, original_close = env.setup_demo, env.set_instruction, env.close_env

    def tracked_setup(*positional, **kwargs):
        active['seed'] = int(kwargs['seed'])
        attempted_seeds.add(active['seed'])
        if len(attempted_seeds) > max(100, episodes * 20):
            raise SeedSearchLimit('Too many expert-rejected seeds; inspect simulator/planner errors before retrying')
        random.seed(active['seed'])
        return original_setup(*positional, **kwargs)

    def tracked_instruction(*positional, **kwargs):
        active['instruction'] = kwargs.get('instruction', positional[0] if positional else None)
        return original_instruction(*positional, **kwargs)

    def tracked_close(*positional, **kwargs):
        if active['instruction'] is not None:
            records.append({'seed': active['seed'], 'instruction': active['instruction'],
                            'success': bool(env.eval_success), 'actions': int(env.take_action_cnt)})
            write_json(destination / 'episodes.json', records)
            active['instruction'] = None
        return original_close(*positional, **kwargs)

    env.setup_demo, env.set_instruction, env.close_env = tracked_setup, tracked_instruction, tracked_close
    started = monotonic()
    fixed_fixtures = None
    if fixed_episodes_path is not None:
        if video and not allow_fixed_video:
            raise ValueError('Fixed-seed timing benchmarks must use --no-video unless --allow-fixed-video is set')
        fixture_records = json.loads(Path(fixed_episodes_path).read_text())
        if len(fixture_records) < episodes:
            raise ValueError(f'Fixed episode file has {len(fixture_records)} records, need {episodes}')
        fixed_fixtures = fixture_records[:episodes]
        required = {'seed', 'instruction'}
        if any(not required.issubset(record) for record in fixed_fixtures):
            raise ValueError('Each fixed episode record needs seed and instruction')

    solver = {
        'algorithm': 'dls',
        'fallback_to_motiongen': os.environ.get('ROBOTWIN_IK_FALLBACK', '1').lower()
                                 in {'1', 'true', 'yes', 'on'},
        'max_attempts': int(os.environ.get('ROBOTWIN_CUROBO_MAX_ATTEMPTS', '10')),
        'parallel_dual_arm': os.environ.get('ROBOTWIN_PARALLEL_EE_PLANNING', '0').lower()
                             in {'1', 'true', 'yes', 'on'},
        'interpolation_dt': float(os.environ.get('ROBOTWIN_CUROBO_INTERPOLATION_DT', str(1 / 250))),
        'cuda_graph': os.environ.get('ROBOTWIN_CUROBO_USE_CUDA_GRAPH', '1').lower()
                      in {'1', 'true', 'yes', 'on'},
    }
    metadata = {'task': task, 'checkpoint': str(checkpoint), 'requested_episodes': episodes, 'seed': seed,
                'normalization_asset': repo_id(model_key(settings, task), settings),
                'instruction_type': settings['instruction_type'], 'execute_steps': settings['execute_steps'],
                'action_horizon': settings['action_horizon'], 'control': 'absolute world EE, xyz+wxyz+gripper, 16D',
                'protocol': ('fixed seed/instruction replay without repeated expert filtering' if fixed_fixtures
                             else 'native RoboTwin eval_policy, expert-solvable test seeds starting at 100000*(1+seed)'),
                'fixed_episodes_path': str(Path(fixed_episodes_path).resolve()) if fixed_episodes_path else None,
                'video_enabled': bool(video),
                'solver': solver}
    write_json(destination / 'evaluation_config.json', metadata)
    try:
        if fixed_fixtures:
            success = _run_fixed_episodes(env, args, model, fixed_fixtures)
            next_seed = max(int(item['seed']) for item in fixed_fixtures) + 1
        else:
            next_seed, success = native.eval_policy(task, env, args, model, 100000 * (1 + seed),
                                                    test_num=episodes, video_size=f"{camera['w']}x{camera['h']}" if video else None,
                                                    instruction_type=settings['instruction_type'])
        if len(records) != episodes or sum(r['success'] for r in records) != success:
            raise RuntimeError('Episode audit does not match native success count')
        result = {**metadata, 'status': 'complete', 'successes': int(success), 'episodes': episodes,
                  'success_rate': float(success / episodes), 'attempted_seeds': len(attempted_seeds),
                  'next_seed': int(next_seed), 'elapsed_seconds': monotonic() - started,
                  'total_actions': sum(record['actions'] for record in records),
                  'timing': _timing_summary(model, env)}
        write_json(destination / 'result.json', result)
        print(f"{task}: {success}/{episodes} = {success / episodes:.1%}; results -> {destination}", flush=True)
    except BaseException as error:
        write_json(destination / 'failure.json', {**metadata, 'error': repr(error),
                                                  'completed_episodes': len(records), 'elapsed_seconds': monotonic() - started})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint-step', type=int)
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--restart-incomplete', action='store_true')
    parser.add_argument('--output-tag')
    parser.add_argument('--fixed-episodes', type=Path)
    parser.add_argument('--allow-fixed-video', action='store_true',
                        help='Save videos during fixed-seed replay; wall-clock timing will include video overhead')
    options = parser.parse_args()
    if options.episodes < 1 or options.seed < 0:
        parser.error('episodes must be positive and seed nonnegative')
    if options.output_tag and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', options.output_tag):
        parser.error('output-tag must be a simple name')
    run(options.task, options.run_dir.resolve(), options.episodes, options.seed, options.checkpoint_step,
        not options.no_video, options.restart_incomplete, options.output_tag,
        options.fixed_episodes.resolve() if options.fixed_episodes else None, options.allow_fixed_video)
