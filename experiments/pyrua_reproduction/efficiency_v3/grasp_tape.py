"""Generate two local seeded first grasps and replay their exact actions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np

from .closure import EpisodeClosure
from .prefix_replay import capture_observation, digest
from .pro2_terminal import bind_steps
from ..pro2_bridge.client import LiberoEnv
from ..pro2_bridge.dynamic_1024 import AuditedRemote
from ..pro2_bridge.host import build_robot
from ..pro2_bridge.vla import Pro2Pi05Client


CONDITIONS = {'0001-F': 'tomato_sauce_1', '0004-F': 'butter_1'}


class TapeModel:
    def __init__(self, native=None, saved=()):
        self.native = native
        self.saved = iter(saved)
        self.chunks = []

    def predict(self, observation, options=None):
        actions = self.native.predict(observation, options) if self.native is not None else next(self.saved)
        actions = np.ascontiguousarray(actions, dtype=np.float32)
        self.chunks.append(actions.copy())
        return actions


def run_grasp(url, vla, tape, proof, *, saved=(), terminal_binding=False):
    from rpent.memory import MemoryManager
    from rpent.utils.rpc.http_rpc import HttpRpcClient

    grasp = proof['archived_first_grasp']
    point = grasp['first_projection']
    pixels = {'agentview': (point['row'], point['col']), 'wrist': (512, 512)}
    remote = AuditedRemote(url)
    events, frames, executed = [], [], []

    def observe():
        frame = capture_observation(remote.reply, pixels)
        for geometry in frame['geometry'].values():
            geometry['pixel'] = list(geometry['pixel'])
        return frame

    with TemporaryDirectory(prefix='pyrua-grasp-tape-') as scratch:
        path = Path(scratch)
        toolkit = None
        try:
            native = Pro2Pi05Client(HttpRpcClient(vla), remote, events.append) if vla else None
            model = TapeModel(native=native, saved=saved)
            env = LiberoEnv(remote, native_policy_inputs=True, **tape['slot'])
            robot, toolkit = build_robot(env, path / 'artifacts',
                                         memory=MemoryManager(root=path / 'memory', memory_access='read_only'),
                                         model=model)
            initial = remote.reply['environment_reproducibility']['initial_state_fingerprint']
            closure = EpisodeClosure(remote.episode_id, remote.session_id, events.append) if terminal_binding else None
            if closure:
                bind_steps(remote, closure)
            frames.append(observe())
            raw_step = env.step

            def observed(action):
                executed.append(np.asarray(action, dtype=np.float32).tolist())
                result = raw_step(action)
                frames.append(observe())
                return result

            env.step = observed
            for row in tape['approach_actions']:
                action = np.asarray(row['action'], dtype=np.float32)
                if digest(action) != row['official_action_sha256']:
                    raise ValueError('Approach tape differs from the official action record')
                toolkit.primitives._step_env(action)
            for frame, ref in zip(frames, proof['checks'], strict=True):
                old = ref['replay']
                for field in ('step', 'images', 'geometry', 'eef_pos', 'eef_quat', 'gripper_qpos',
                              'official_goals'):
                    if frame[field] != old[field]:
                        raise ValueError(f'Prefix differs at step {frame["step"]} in {field}')
            token = closure.tool_started() if closure else None
            pick = robot.pi0_pick(**grasp['grasp_arguments'])
            if closure:
                closure.tool_finished(token, 'local-fixed-grasp', delivered=True)
            return {
                'initial': initial, 'frames': frames, 'actions': executed,
                'chunks': [x.tolist() for x in model.chunks], 'grasp_receipt': asdict(pick),
                'events': events,
            }
        finally:
            if toolkit is not None:
                toolkit.close()
            remote.close_transport()


def possession(frames, name, prefix):
    initial = np.array(frames[prefix]['audit']['grasp_objects'][name]['xyz'])
    result = []
    for frame in frames:
        obj = frame['audit']['grasp_objects'][name]
        elevation = float(obj['xyz'][2] - initial[2])
        result.append({'step': frame['step'], 'object_elevation_m': elevation,
                       'object_xyz': obj['xyz'], 'relative_to_eef': obj['relative_to_eef'],
                       'eef_xyz': frame['eef_pos'], 'gripper_qpos': frame['gripper_qpos'],
                       'object_contacts': obj['contacts']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official', required=True)
    parser.add_argument('--vla', required=True)
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for url in (args.official, args.vla):
        address = urlsplit(url)
        if address.scheme != 'http' or address.hostname != '127.0.0.1':
            parser.error('Use only isolated loopback endpoints')
    args.output.mkdir()
    tapes = json.loads((args.prefix / 'verified-action-tapes.json').read_text())
    proof = json.loads((args.prefix / 'prefix-result.json').read_text())
    for key, target in CONDITIONS.items():
        tape = tapes[key]
        source = run_grasp(args.official, args.vla, tape, proof[key])
        (args.output / f'{key}-generated.json').write_text(json.dumps(source, indent=2) + '\n')
        print(key, 'generated', len(source['chunks']), 'chunks', flush=True)
        results = {
            arm: run_grasp(args.official, None, tape, proof[key], saved=source['chunks'],
                           terminal_binding=arm == 'R')
            for arm in ('F', 'R')
        }
        result = {
            'target': target, 'frames': len(source['frames']), 'actions': len(source['actions']),
            'same_reset': all(x['initial'] == source['initial'] for x in results.values()),
            'exact_actions': all(x['actions'] == source['actions'] for x in results.values()),
            'exact_frames': all(x['frames'] == source['frames'] for x in results.values()),
            'same_receipt': all(x['grasp_receipt'] == source['grasp_receipt'] for x in results.values()),
            'bound_guard_events': results['R']['events'],
        }
        for arm, rec in results.items():
            (args.output / f'{key}-{arm}-replay.json').write_text(json.dumps(rec, indent=2) + '\n')
        trace = possession(source['frames'], target, tape['first_missing_vla_action_at_step_index'])
        (args.output / f'{key}-possession.json').write_text(json.dumps(trace, indent=2) + '\n')
        (args.output / f'{key}-comparison.json').write_text(json.dumps(result, indent=2) + '\n')
        print(key, json.dumps(result), flush=True)
        if not all(result[field] for field in ('same_reset', 'exact_actions', 'exact_frames', 'same_receipt')):
            raise SystemExit('The fixed tape replay diverged')


if __name__ == '__main__':
    main()
