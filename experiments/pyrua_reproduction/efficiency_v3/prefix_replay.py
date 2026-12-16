"""Reconstruct and verify archived deterministic approaches before the first VLA call."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np

from .closure import EpisodeClosure
from .pro2_terminal import bind_steps
from .replay import read
from ..pro2_bridge.client import LiberoEnv
from ..pro2_bridge.dynamic_1024 import AuditedRemote
from ..pro2_bridge.host import build_robot
from ..pro2_bridge.sensor import CAMERAS, back_project, camera_frame


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def archive(root, identifier):
    attempt, = (root / identifier).glob('attempt-*.accepted')
    episode = attempt / 'run/episode'
    events = list(read(episode / 'pro2-events.jsonl'))
    config = next(row for row in events if row['event'] == 'episode_configuration')
    approach = next(row for row in events if row['event'] == 'primitive_start' and row['name'] == 'move_to')
    grasp = next(row for row in events if row['event'] == 'primitive_start' and row['name'] == 'pi0_pick')
    endpoint = next(row for row in events if row['event'] == 'primitive_end' and row['name'] == 'pi0_pick')
    if approach['step'] != 0:
        raise ValueError('Expected the historical approach to start from reset')
    observations = [row for row in events if row['event'] == 'observation']
    spec = {key: config[key] for key in ('suite', 'task_id', 'seed', 'init_state_id', 'variant',
                                         'control_mode', 'camera_height', 'camera_width', 'max_steps')}
    call = next(row for row in read(episode / 'calls.jsonl') if row['tool'] == 'pi0_pick')
    candidates = [episode.parent / 'native-vla-rng.jsonl', attempt / 'services/native-vla-rng.jsonl']
    rng = [row for row in read(next(path for path in candidates if path.is_file()))
           if row['event'] == 'before_predict']
    rng_start = {key: rng[0][key] for key in ('cpu_rng_sha256', 'cuda_rng_sha256')}
    samples = next(row for row in events if row['event'] == 'primitive_start' and row['name'] == 'back_project')
    return spec, approach['arguments'], observations[:grasp['step'] + 1], {
        'first_vla_step': grasp['step'],
        'grasp_end_step': endpoint['step'],
        'grasp_arguments': grasp['arguments'],
        'grasp_replies': call['summary'],
        'first_rng': rng_start,
        'first_projection': samples['arguments'],
    }


def official_hashes(root):
    result = {}
    server, = root.glob('official-runtime.*/server.log')
    for line in server.open():
        if not line.startswith('{'):
            continue
        row = json.loads(line)
        if row['event'] == 'step_committed':
            result[row['request_id']] = row['action_sha256']
    return result


def capture_observation(reply, pixels):
    obs = reply['observation']
    inputs = {name: digest(array) for name, array in obs.items() if name.endswith('_image')}
    geometry = {}
    for camera in CAMERAS:
        for policy in (False, True):
            rgb, depth, meta = camera_frame(obs, camera, policy=policy)
            point = pixels[camera] if not policy else (128, 128)
            xyz = back_project(obs, camera, *point, policy=policy)
            geometry[camera + ('_256' if policy else '_1024')] = {
                'shape': list(rgb.shape), 'rgb': digest(rgb), 'depth': digest(depth),
                'K': digest(meta['intrinsic_K']), 'cam_to_world': digest(meta['extrinsic_cam2world']),
                'pixel': point, 'xyz': xyz.tolist(), 'frame_step': meta['frame_step'],
            }
    return {
        'step': reply.get('next_step_index', 0), 'images': inputs, 'geometry': geometry,
        'eef_pos': obs['robot0_eef_pos'].tolist(), 'eef_quat': obs['robot0_eef_quat_xyzw'].tolist(),
        'gripper_qpos': obs['robot0_gripper_qpos'].tolist(),
        'official_goals': reply.get('goal_predicate_progress', reply.get('info', {}).get('goal_predicate_progress')),
        'audit': reply['sensor_audit'],
    }


def replay(url, spec, command, archived_actions, pixels):
    from rpent.memory import MemoryManager

    with TemporaryDirectory(prefix='v3-first-grasp-prefix-') as work:
        path = Path(work)
        remote = AuditedRemote(url)
        toolkit = None
        try:
            env = LiberoEnv(remote, native_policy_inputs=True, **spec)
            robot, toolkit = build_robot(env, path / 'artifacts',
                                         memory=MemoryManager(root=path / 'memory', memory_access='read_only'))
            before = capture_observation(remote.reply, pixels)
            initial = remote.reply['environment_reproducibility']['initial_state_fingerprint']
            genesis = robot.back_project(*pixels['agentview'], camera='agentview', step=0).world_xyz
            samples = [before]
            tape = []
            step = env.step

            def observed(action):
                tape.append(np.asarray(action, dtype=np.float32).copy())
                result = step(action)
                samples.append(capture_observation(remote.reply, pixels))
                return result

            env.step = observed
            guard_events = []
            if archived_actions is None:
                move_result = robot.move_to(**command)
            else:
                closure = EpisodeClosure(remote.episode_id, remote.session_id, guard_events.append)
                bind_steps(remote, closure)
                token = closure.tool_started()
                for action in archived_actions:
                    toolkit.primitives._step_env(action)
                closure.tool_finished(token, 'offline-prefix', delivered=True)
                move_result = None
            return initial, samples, tape, genesis, guard_events, (
                str(move_result) if move_result is not None else None)
        finally:
            if toolkit is not None:
                toolkit.close()
            remote.close_transport()


def check(root, url, destination):
    hashes = official_hashes(root)
    results = {}
    for identifier in ('0001-F', '0002-R', '0003-R', '0004-F'):
        spec, command, observations, grasp = archive(root, identifier)
        projection = grasp['first_projection']
        pixels = {'agentview': (projection['row'], projection['col']), 'wrist': (512, 512)}
        initial, first, tape, tool_xyz, _, response = replay(url, spec, command, None, pixels)
        second_initial, second, replayed, second_xyz, events, _ = replay(url, spec, command, tape, pixels)
        expected = [hashes[row['request_id']] for row in observations[1:]]
        checks = []
        for historical, left, right in zip(observations, first, second, strict=True):
            checks.append({
                'step': left['step'],
                'matches_historical_rgb': historical['images'] == left['images'],
                'matches_historical_eef': historical['eef_pos'] == left['eef_pos'],
                'matches_historical_goals': historical['goal_predicate_progress'] == left['official_goals'],
                'same_fixed_tape_frame': left == right,
                'replay': left,
            })
        report = {
            'slot': spec, 'approach': command, 'archived_first_grasp': grasp,
            'initial_matches': initial == second_initial == observations[0]['reproducibility']['initial_state_fingerprint'],
            'verified_action_prefix': len(tape), 'historical_action_hashes_match': [digest(a) for a in tape] == expected,
            'same_tape': [digest(a) for a in tape] == [digest(a) for a in replayed],
            'tool_projection_step0': tool_xyz, 'same_frozen_tool_projection': tool_xyz == second_xyz,
            'final_approach_tool_reply': response, 'guard_events': events, 'checks': checks,
        }
        results[identifier] = report
        destination.write_text(json.dumps(results, indent=2) + '\n')
        print(identifier, 'actions', len(tape), 'historical hashes', report['historical_action_hashes_match'],
              'same tape parity', sum(row['same_fixed_tape_frame'] for row in checks), '/', len(checks),
              flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    url = urlsplit(args.server)
    if url.scheme != 'http' or url.hostname != '127.0.0.1':
        parser.error('Use the isolated official server on loopback')
    if args.output.exists():
        parser.error('Use a new output file')
    check(args.archive, args.server, args.output)


if __name__ == '__main__':
    main()
