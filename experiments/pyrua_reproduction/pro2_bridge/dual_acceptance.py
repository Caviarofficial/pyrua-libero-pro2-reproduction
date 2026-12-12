"""Replay both accepted Long 8 action traces with models disabled."""
import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
from libero_remote.environment.task_manifest import TaskManifest

from .environment import DualResolutionAdapter
from .perturbation_check import digest
from .sensor import CAMERAS, back_project, camera_frame

CASES = ('BASE', 'D07', 'D10')


def read_sample(obs):
    samples = {}
    for camera, name in CAMERAS.items():
        for size in (256, 1024):
            policy = size == 256
            prefix = name + ('_policy' if policy else '')
            rgb, depth, meta = camera_frame(obs, camera, policy=policy)
            assert rgb.shape == (size, size, 3)
            assert depth.shape == (size, size, 1) and np.isfinite(depth).all()
            samples[prefix] = dict(
                frame=meta['frame_step'], pose=meta['extrinsic_cam2world'].tolist(),
                rgb=digest(rgb), depth=digest(depth), calibration=digest(obs[prefix + '_calibration_depth']),
                projection=back_project(obs, camera, size // 2, size // 2, policy=policy).tolist(),
            )
        lo, hi = samples[name + '_policy'], samples[name]
        assert lo['frame'] == hi['frame'] and lo['pose'] == hi['pose'], name
        assert np.allclose(obs[name + '_policy_calibration_depth'][:9].reshape(3, 3),
                           np.diag([.25, .25, 1]) @ obs[name + '_calibration_depth'][:9].reshape(3, 3))
        assert not np.array_equal(obs[name + '_policy_image'], obs[name + '_image'][::4, ::4])
    return samples


def track(manifest, configuration, saved):
    adapter = DualResolutionAdapter()
    try:
        spec = dict(suite='libero_10', task_id=8, variant=configuration['case_id'],
                    seed=configuration['seed'], init_state_id=configuration['init_state_id'],
                    camera_names=list(CAMERAS.values()), camera_width=1024, camera_height=1024,
                    max_steps=520, control_mode='relative',
                    _bddl_path=str(manifest.resolve_bddl('libero_10', 8, configuration['case_id'])))
        initial = adapter.create(spec)
        assert initial['environment_reproducibility'] == saved['reset']
        frames = [dict(sensors=read_sample(initial['observation']),
                       goals=initial['goal_predicate_progress'],
                       eef=initial['observation']['robot0_eef_pos'].tolist())]
        assert [g['satisfied'] for g in frames[0]['goals']] == [False, False, True]
        for i, action in enumerate(saved['actions'], 1):
            reply = adapter.step(np.asarray(action['requested'], dtype=np.float32))
            official = saved['frames'][i]
            assert all(reply[k] == v for k, v in official['decision'].items()), (spec['variant'], i)
            assert reply['sensor_audit']['events'] == official['events']
            assert reply['sensor_audit']['trigger_step'] == official['trigger_step']
            obs = reply['observation']
            assert all(digest(obs[k]) == h for k, h in official['hashes'].items()
                       if k.startswith('robot0_') and k != 'robot0_eye_in_hand_image'), (spec['variant'], i)
            goals = reply['info']['goal_predicate_progress']
            assert len(goals) == 3
            frames.append(dict(sensors=read_sample(obs), goals=goals, eef=obs['robot0_eef_pos'].tolist()))
        return frames, reply['sensor_audit']
    finally:
        adapter.close()


def run(manifest, trace):
    specs = {c['case_id']: c for c in trace['configuration']}
    runs = {}
    audits = {}
    for case in CASES:
        runs[case], audits[case] = track(manifest, specs[case], trace['official'][case])
        gc.collect()
    base, move, freeze = (runs[v] for v in CASES)
    moved = audits['D07']['trigger_step']
    frozen = audits['D10']['trigger_step']
    count = audits['D10']['event_duration_steps']
    resume = frozen + count + 1
    assert moved is not None and frozen is not None and count == 24
    for name in base[0]['sensors']:
        for i in range(moved + 1):
            assert move[i]['sensors'][name]['pose'] == base[i]['sensors'][name]['pose']
        changed = move[moved + 1]['sensors'][name]
        assert all(changed[k] != base[moved + 1]['sensors'][name][k]
                   for k in ('rgb', 'depth', 'pose', 'calibration', 'projection')), name
        held = freeze[frozen]['sensors'][name]
        assert all(freeze[i]['sensors'][name] == held for i in range(frozen + 1, resume)), name
        live = freeze[resume]['sensors'][name]
        assert live['frame'] != held['frame'] and live['frame'] == base[resume]['sensors'][name]['frame'], name
        assert all(live[k] == base[resume]['sensors'][name][k]
                   for k in ('pose', 'depth', 'calibration', 'projection')), name
        assert live['rgb'] != held['rgb'] or live['depth'] != held['depth'], name
    assert freeze[frozen]['eef'] != freeze[resume - 1]['eef']
    return dict(passed=True, seed=specs['BASE']['seed'], init=specs['BASE']['init_state_id'],
                verified_per_case={k: len(v) for k, v in runs.items()},
                D07=moved, D10=frozen, freeze_frames=count, first_live_frame=resume, runs=runs)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trace', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    manifest = TaskManifest.load(os.environ['LIBERO_REMOTE_TASK_MANIFEST'])
    report = run(manifest, json.loads(args.trace.read_text()))
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print({k: v for k, v in report.items() if k != 'runs'}, flush=True)
