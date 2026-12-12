"""Compare official and RGB-D sessions in local workers. No policy or model."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from libero_remote.environment.task_manifest import TaskManifest
from libero_remote.protocol.models import CreateSessionRequest, ResetRequest, StepRequest
from libero_remote.server.session_manager import SessionManager

from .sensor import CAMERAS, back_project, camera_frame
from .session import create_session


def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def summarize_frame(result):
    obs = result['observation']
    frames = {k: digest(v) for k, v in obs.items()}
    report = {'observation': frames, 'audit': result.get('sensor_audit'),
              'step': result['step_index'], 'eef_pos': obs['robot0_eef_pos'].tolist()}
    if all(name + '_depth' in obs for name in CAMERAS.values()):
        report['sensor'] = {}
        for camera, name in CAMERAS.items():
            _, depth, meta = camera_frame(obs, camera)
            assert np.isfinite(depth).all() and float(np.ptp(depth)) > 0
            assert 0 < meta['depth_near'] < meta['depth_far']
            xyz = back_project(obs, camera, 31, 45)
            point = np.linalg.solve(meta['extrinsic_cam2world'], np.r_[xyz, 1])
            projected = meta['intrinsic_K'] @ point[:3]
            assert np.allclose(projected[:2] / projected[2], [45, 31], atol=1e-9)
            report['sensor'][camera] = {
                'frame_step': meta['frame_step'],
                'camera_position': meta['extrinsic_cam2world'][:3, 3].tolist(),
                'near': meta['depth_near'], 'far': meta['depth_far'],
                'xyz': xyz.tolist(),
            }
    if 'success' in result:
        report['verdict'] = {k: result[k] for k in ('success', 'terminated', 'truncated', 'reward')}
    return report


def actions(count):
    # Open gripper. Alternating lateral motion keeps wrist images and calibration
    # moving without needing a task-specific controller.
    for i in range(count):
        if i < 26:
            yield [.47, .57, -.49, 0, 0, 0, -1]
            continue
        direction = 1 if (i // 8) % 2 == 0 else -1
        yield [0, direction * .18, 0, 0, 0, direction * .10, -1]


async def replay(manifest, variant, backend, init, seed):
    manager = SessionManager(backend, task_manifest=manifest, worker_timeout_seconds=90)
    try:
        spec = CreateSessionRequest(suite='libero_spatial', task_id=0, variant=variant,
                                    seed=seed, init_state_id=init, camera_width=96,
                                    camera_height=96, max_steps=64)
        created = await create_session(manager, spec)
        sid = created['session_id']
        first = await manager.reset(sid, ResetRequest(init_state_id=init, seed=seed))
        frames = [summarize_frame(first)]
        for i, action in enumerate(actions(64)):
            result = await manager.step(sid, StepRequest(
                episode_id=first['episode_id'], expected_step_index=i,
                request_id=f'action-{i}', action=action))
            frames.append(summarize_frame(result))
            if result['terminated'] or result['truncated']:
                break
        return {'reset': first['environment_reproducibility'],
                'frames': frames, 'outcome': await manager.episode_outcome(sid)}
    finally:
        await manager.close_all()


async def main(output):
    manifest = TaskManifest.load(os.environ['LIBERO_REMOTE_TASK_MANIFEST'])
    reports = {}
    for variant in ('base', 'S15', 'D07', 'D10'):
        print('Checking', variant, flush=True)
        rgb = await replay(manifest, variant, 'rgb-audit', 0, 142)
        rgbd = await replay(manifest, variant, 'rgbd', 0, 142)
        reports[variant] = {'rgb': rgb, 'rgbd': rgbd}
        output.write_text(json.dumps(reports, indent=2))
        assert rgb['reset'] == rgbd['reset'], variant
        assert len(rgb['frames']) == len(rgbd['frames'])
        for left, right in zip(rgb['frames'], rgbd['frames']):
            assert all(right['observation'][key] == value
                       for key, value in left['observation'].items()), (variant, left['step'])
            assert left.get('verdict') == right.get('verdict')
            if left['step'] or 'verdict' in left:
                # Sensor metadata is captured before check_success/language access.
                assert left['audit']['events'] == right['audit']['events'], (variant, left['step'])
        for key in ('status', 'success', 'terminated', 'truncated', 'reward',
                    'step_count', 'action_chain_hash'):
            assert rgb['outcome'][key] == rgbd['outcome'][key], (variant, key)
    verify_disturbances(reports)
    print('PASS: BASE, S15, D07, D10', flush=True)


def verify_disturbances(reports):
    base = reports['base']['rgbd']['frames']
    static = reports['S15']['rgbd']['frames']
    dynamic = reports['D07']['rgbd']['frames']
    frozen = reports['D10']['rgbd']['frames']
    assert not np.allclose(static[0]['sensor']['agentview']['camera_position'],
                           base[0]['sensor']['agentview']['camera_position'])
    trigger = dynamic[-1]['audit']['trigger_step']
    freeze = frozen[-1]['audit']['trigger_step']
    duration = frozen[-1]['audit']['event_duration_steps']
    assert any(e['event'] == 'dynamic_camera_offset' for e in dynamic[-1]['audit']['events'])
    assert any(e['event'] == 'frame_freeze' for e in frozen[-1]['audit']['events'])
    resumed = freeze + duration + 1
    offset = (np.array(dynamic[trigger+1]['sensor']['agentview']['camera_position'])
              - base[trigger+1]['sensor']['agentview']['camera_position'])
    event = next(e for e in dynamic[-1]['audit']['events'] if e['event'] == 'dynamic_camera_offset')
    assert np.allclose(offset, event['camera_offset_xyz'])
    for camera, name in CAMERAS.items():
        for suffix in ('_image', '_depth', '_calibration_depth'):
            key = name + suffix
            assert dynamic[trigger]['observation'][key] == base[trigger]['observation'][key]
            assert dynamic[trigger+1]['observation'][key] != base[trigger+1]['observation'][key]
            for i in range(freeze + 1, resumed):
                assert frozen[i]['observation'][key] == frozen[freeze]['observation'][key]
            assert frozen[resumed]['observation'][key] == base[resumed]['observation'][key]
        for i in range(freeze + 1, resumed):
            assert frozen[i]['sensor'][camera]['xyz'] == frozen[freeze]['sensor'][camera]['xyz']
        assert frozen[resumed]['sensor'][camera]['frame_step'] == freeze + duration
    assert frozen[freeze]['observation']['robot0_eef_pos'] != frozen[resumed-1]['observation']['robot0_eef_pos']
    return {'d07_trigger': trigger, 'd07_agentview_delta_m': offset.tolist(),
            'd10_trigger': freeze, 'd10_frozen_frames_per_camera': duration,
            'd10_first_resumed_perturbation_step': freeze+duration}


if __name__ == '__main__':
    asyncio.run(main(Path(sys.argv[1])))
