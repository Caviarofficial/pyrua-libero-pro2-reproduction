"""Model-free check at native PyRUA resolution, with production tool reads."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from libero_remote import RemoteLiberoEnv
from robots.libero.tools import dump_state
from rpent.memory import MemoryManager

from .acceptance import actions, digest
from .client import LiberoEnv
from .host import build_robot
from .sensor import CAMERAS, back_project, camera_frame

PIXELS = [(512, 512), (330, 460), (700, 570)]


class AuditedRemote(RemoteLiberoEnv):
    def __init__(self, url):
        super().__init__(url, timeout=120)
        handle = self._transport._handle

        def capture(response):
            self.reply = handle(response)
            return self.reply

        self._transport._handle = capture


def snapshot(remote, robot=None, toolkit=None, step=0):
    reply = remote.reply
    obs = reply['observation']
    frame = {
        'observation': {key: digest(v) for key, v in obs.items()},
        'audit': reply.get('sensor_audit'),
        'verdict': {k: reply[k] for k in ('success', 'terminated', 'truncated', 'reward') if k in reply},
    }
    if robot is None:
        return frame
    frame['sensor'] = {}
    for camera in CAMERAS:
        rgb, depth, meta = camera_frame(obs, camera)
        tool_rgb = robot.image(camera, step=step)
        assert rgb.shape == (1024, 1024, 3) and np.array_equal(rgb, tool_rgb)
        assert depth.shape[:2] == (1024, 1024) and np.isfinite(depth).all()
        assert 0 < meta['depth_near'] < meta['depth_far'] and np.ptp(depth) > 0
        world = toolkit.state.load(f'{camera}_world_high.npz', step=step)
        assert world.shape == (1024, 1024, 3)
        samples = []
        for row, col in PIXELS:
            expected = back_project(obs, camera, row, col)
            # Frozen RPent stores float16 coordinates and the tool rounds to 4 decimals.
            measured = robot.back_project(row, col, camera=camera, step=step)
            assert measured.image_size == (1024, 1024) and measured.step == step
            expected_quantized = expected.astype(np.float16).astype(float)
            error = float(np.max(np.abs(expected - measured.world_xyz)))
            grid_error = float(np.max(np.abs(world[row, col].astype(float) - expected_quantized)))
            assert grid_error <= .004 and error <= .004, (step, camera, row, col, error)
            samples.append({'pixel': [row, col], 'xyz': measured.world_xyz, 'error_m': error})
        frame['sensor'][camera] = {
            'frame_step': meta['frame_step'], 'world_map_sha256': digest(world),
            'rgb_sha256': digest(tool_rgb), 'samples': samples,
            'position': meta['extrinsic_cam2world'][:3, 3].tolist(),
        }
    return frame


def track(url, variant, scratch, *, rgbd):
    spec = dict(suite='libero_spatial', task_id=0, seed=142, init_state_id=0,
                variant=variant, control_mode='relative', max_steps=64,
                camera_height=1024, camera_width=1024)
    remote = AuditedRemote(url)
    toolkit = None
    try:
        if rgbd:
            env = LiberoEnv(remote, **spec)
            memory = MemoryManager(root=scratch / 'memory', memory_access='read_only')
            robot, toolkit = build_robot(env, scratch / 'artifacts', memory=memory)
        else:
            remote.reset(**spec)
            robot = None
        initial = remote.reply['environment_reproducibility']
        frames = [snapshot(remote, robot, toolkit)]
        for step, action in enumerate(actions(64), 1):
            if rgbd:
                toolkit.primitives._step_env(action)
                dump_state(toolkit.primitives, toolkit.state)
                assert robot.done == bool(remote.reply['success'])
            else:
                remote.step(action)
            frames.append(snapshot(remote, robot, toolkit, step))
            if remote.reply['terminated'] or remote.reply['truncated']:
                break
        if rgbd:
            reset = snapshot_history(robot, frames[0])
            assert reset, 'Historical step=0 changed'
        result = remote.result()
        assert result['step_count'] == 64 and result['truncated'] and not result['success']
        return {'reset': initial, 'frames': frames, 'outcome': result}
    finally:
        if toolkit is not None:
            toolkit.close()
        remote.close_transport()


def snapshot_history(robot, first):
    for camera, entry in first['sensor'].items():
        if digest(robot.image(camera, step=0)) != entry['rgb_sha256']:
            return False
        for sample in entry['samples']:
            if robot.back_project(*sample['pixel'], camera=camera, step=0).world_xyz != sample['xyz']:
                return False
    return True


def check_pair(left, right):
    assert left['reset'] == right['reset']
    assert len(left['frames']) == len(right['frames']) == 65
    for i, (a, b) in enumerate(zip(left['frames'], right['frames'])):
        assert all(b['observation'][key] == h for key, h in a['observation'].items()), i
        assert a['verdict'] == b['verdict'], i
        if i:
            assert a['audit']['events'] == b['audit']['events'], i
    for key in ('status', 'success', 'terminated', 'truncated', 'reward', 'step_count', 'action_chain_hash'):
        assert left['outcome'][key] == right['outcome'][key]


def compare_dynamic(base, dynamic, frozen):
    moved = dynamic[-1]['audit']['trigger_step']
    start = frozen[-1]['audit']['trigger_step']
    duration = frozen[-1]['audit']['event_duration_steps']
    assert moved == start == 22 and duration == 24
    assert any(event['event'] == 'dynamic_camera_offset' for event in dynamic[-1]['audit']['events'])
    assert any(event['event'] == 'frame_freeze' for event in frozen[-1]['audit']['events'])
    resumed = start + duration + 1
    for camera, name in CAMERAS.items():
        for suffix in ('_image', '_depth', '_calibration_depth'):
            key = name + suffix
            assert all(dynamic[i]['observation'][key] == base[i]['observation'][key]
                       for i in range(moved+1))
            assert dynamic[moved+1]['observation'][key] != base[moved+1]['observation'][key]
            assert all(frozen[i]['observation'][key] == frozen[start]['observation'][key]
                       for i in range(start+1, resumed))
            assert all(frozen[i]['observation'][key] == base[i]['observation'][key]
                       for i in range(resumed, len(base)))
        for i in range(start+1, resumed):
            assert frozen[i]['sensor'][camera] == frozen[start]['sensor'][camera]
        assert frozen[resumed]['sensor'][camera] == base[resumed]['sensor'][camera]
        assert dynamic[moved+1]['sensor'][camera]['world_map_sha256'] != base[moved+1]['sensor'][camera]['world_map_sha256']
        assert [x['xyz'] for x in dynamic[moved+1]['sensor'][camera]['samples']] != [
            x['xyz'] for x in base[moved+1]['sensor'][camera]['samples']]
    assert frozen[start]['observation']['robot0_eef_pos'] != frozen[resumed-1]['observation']['robot0_eef_pos']
    return {'D07_trigger_step': moved, 'D10_trigger_step': start,
            'D10_frozen_frames_per_camera': duration, 'D10_resume_step': start+duration}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('rgb_url')
    parser.add_argument('rgbd_url')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = {}
    for variant in ('base', 'D07', 'D10'):
        for mode, url in [('rgb', args.rgb_url), ('rgbd', args.rgbd_url)]:
            print(f'Running {variant}/{mode}', flush=True)
            with TemporaryDirectory(prefix='pyrua-pro2-1024-') as directory:
                report.setdefault(variant, {})[mode] = track(
                    url, variant, Path(directory), rgbd=mode == 'rgbd')
            args.output.write_text(json.dumps(report, indent=2))
        check_pair(report[variant]['rgb'], report[variant]['rgbd'])
        print(f'{variant}: official pair passed', flush=True)
    summary = compare_dynamic(*(report[v]['rgbd']['frames'] for v in ('base', 'D07', 'D10')))
    summary['paired_images'] = 3 * 65 * 2
    summary['projection_samples'] = 3 * 65 * 2 * len(PIXELS)
    summary['max_projection_error_m'] = max(
        s['error_m'] for r in report.values() for f in r['rgbd']['frames']
        for c in f['sensor'].values() for s in c['samples'])
    args.output.with_name('summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
