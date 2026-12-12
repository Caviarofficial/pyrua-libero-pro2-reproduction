"""Frozen PyRUA play with only the LIBERO boot seam replaced."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from libero_remote import RemoteLiberoEnv
from pyrualean import play
from pyrualean.hosts import rpent_libero
from rpent.memory import MemoryManager
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .client import LiberoEnv
from .host import build_robot
from .vla import Pro2Pi05Client


def boot(cell, out_dir, *, rpent_root=None, vla_endpoint, sam3_endpoint):
    del rpent_root
    remote = RemoteLiberoEnv(os.environ['PYRUA_PRO2_URL'], timeout=120)
    log = out_dir / 'pro2-events.jsonl'
    handle = remote._transport._handle
    init_state_id = int(os.environ.get('PYRUA_PRO2_INIT_STATE_ID', '0'))
    max_steps = os.environ.get('PYRUA_PRO2_MAX_STEPS')
    expected_state = os.environ.get('PYRUA_PRO2_EXPECTED_INITIAL_STATE')
    native_policy_inputs = os.environ.get('PYRUA_PRO2_NATIVE_POLICY') == '1'
    audit_goals = os.environ.get('PYRUA_PRO2_GOAL_AUDIT') == '1'
    shared = os.environ.get('PYRUA_PRO2_PREFIX_PROOF')
    guard = None
    if shared:
        from .shared_prefix import PrefixGuard

        guard = PrefixGuard(Path(shared), os.environ['PYRUA_PRO2_VARIANT'])

    def record(data):
        with log.open('a') as stream:
            stream.write(json.dumps({'time_unix': time.time(), **data}, default=str) + '\n')

    def capture(response):
        reply = handle(response)
        if 'observation' in reply:
            if guard:
                guard.check(reply)
            observation = reply['observation']
            reproducibility = reply.get('environment_reproducibility')
            if expected_state and reproducibility is not None:
                if reproducibility['initial_state_fingerprint'] != expected_state:
                    raise RuntimeError('Official reset differs from the accepted initial state')
            goal_progress = reply.get('goal_predicate_progress', reply.get('info', {}).get('goal_predicate_progress'))
            if audit_goals and (not isinstance(goal_progress, list) or not goal_progress
                                or any(not isinstance(goal.get('satisfied'), bool) for goal in goal_progress)):
                raise RuntimeError('Missing official goal predicates in observation')
            record({
                'event': 'observation', 'step': reply.get('next_step_index', 0),
                'reproducibility': reply.get('environment_reproducibility'),
                'audit': reply.get('sensor_audit'),
                **({'goal_predicate_progress': goal_progress} if audit_goals else {}),
                'images': {key: hashlib.sha256(np.asarray(v).tobytes()).hexdigest()
                           for key, v in observation.items() if key.endswith('_image')},
                'frames': {key: int(v[27]) for key, v in observation.items()
                           if key.endswith('_calibration_depth')},
                'eef_pos': observation['robot0_eef_pos'].tolist(),
                **{key: reply[key] for key in ('terminated', 'truncated', 'success', 'request_id') if key in reply},
            })
        return reply

    remote._transport._handle = capture
    spec = dict(suite=cell.suite, task_id=cell.task, seed=cell.seed, init_state_id=init_state_id,
                variant=os.environ['PYRUA_PRO2_VARIANT'], control_mode='relative',
                camera_height=1024, camera_width=1024)
    if max_steps is not None:
        spec['max_steps'] = int(max_steps)
    record({'event': 'episode_configuration', 'native_policy_inputs': native_policy_inputs,
            'official_goal_audit': audit_goals, 'prefix_steps': len(guard.proof['actions']) if guard else 0, **spec})
    env = LiberoEnv(remote, native_policy_inputs=native_policy_inputs,
                    prefix_actions=guard.proof['actions'] if guard else (), **spec)
    try:
        memory = MemoryManager(root=out_dir / '_memory', memory_access='read_only')
        model = Pro2Pi05Client(HttpRpcClient(vla_endpoint), remote, record)
        sam = Sam3Client(HttpRpcClient(sam3_endpoint))
        _, toolkit = build_robot(env, out_dir, memory=memory, model=model, sam3_client=sam)
        if guard:
            assert len(guard.checks) == len(guard.proof['actions']) + 1
            for frame in env.prefix_frames:
                toolkit.primitives.record_frame({'main_images': frame})
            toolkit._action_frame_cursor = toolkit.primitives.recorded_frame_count()
            env.prefix_frames.clear()
            record({'event': 'shared_prefix_accepted', 'step': remote.next_step_index,
                    'pixel_differences': guard.checks})
    except BaseException:
        if guard:
            guard.close()
        env.close()
        raise

    execute = toolkit.execute_tool
    close = toolkit.close

    def observed_execute(name, arguments):
        before = remote.next_step_index
        record({'event': 'primitive_start', 'name': name, 'arguments': arguments, 'step': before})
        try:
            return execute(name, arguments)
        finally:
            record({'event': 'primitive_end', 'name': name, 'step': remote.next_step_index})

    def close_episode():
        try:
            if env.terminated or env.truncated:
                record({'event': 'official_outcome', **remote.result()})
            else:
                record({'event': 'official_nonterminal_stop', 'success': env.success,
                        'step_count': remote.next_step_index,
                        'session_id': remote.session_id, 'episode_id': remote.episode_id})
        finally:
            try:
                close()
            finally:
                env.close()

    toolkit.execute_tool = observed_execute
    toolkit.close = close_episode
    return toolkit, []


if __name__ == '__main__':
    rpent_libero.boot = boot
    raise SystemExit(play.main())
