"""Fixed-action Long acceptance. Uses official RGB and local RGB-D adapters without models."""
import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
from libero.libero.envs import nonphysical_perturbations as perturbation
from libero_remote.environment.libero import LiberoEnvironmentAdapter
from libero_remote.environment.task_manifest import TaskManifest

from .environment import RGBDAdapter
from .perturbation_check import CAMERAS, compact, fixture, start_observing
from .sensor import CAMERAS as SENSOR_CAMERAS, back_project

CASES = ('BASE', 'D07', 'D10')
SENSOR_SUFFIXES = ('_image', '_depth', '_calibration_depth')


def approach_from_above(adapter):
    """Move the open gripper toward goal entities through clearance waypoints."""
    env = adapter._env.env
    path = []

    def eef():
        return np.array(env.sim.data.site_xpos[env.robots[0].eef_site_id])

    for name in perturbation._goal_interaction_targets(env):
        target = perturbation._entity_pose(env, name)[0].copy()
        current = eef()
        clearance = max(current[2] + .05, target[2] + .25)
        for waypoint in ([current[0], current[1], clearance],
                         [target[0], target[1], clearance], target + [0, 0, .08]):
            for _ in range(36):
                delta = waypoint - eef()
                if np.linalg.norm(delta) <= .015:
                    break
                action = np.r_[np.clip(delta / .038, -.65, .65), [0, 0, 0, -1]].astype(np.float32)
                result = adapter.step(action)
                path.append(action.tolist())
                if (env.perturbation_runtime.diagnostics()['trigger_step'] is not None
                        or result['terminated'] or result['truncated']):
                    return path
    return path


def drive(manifest, row, adapter_type, action_path, samples, *, overhead=False):
    adapter = adapter_type()
    task, case = row['base_task_id'], row['case_id']
    try:
        initial = adapter.create(dict(
            suite='libero_10', task_id=task, variant=case, seed=row['seed'],
            init_state_id=row['init_state_id'], camera_names=list(CAMERAS),
            camera_width=1024, camera_height=1024, max_steps=row['max_steps'],
            control_mode='relative',
            _bddl_path=str(manifest.resolve_bddl('libero_10', task, case)),
        ))
        actions = start_observing(adapter._env.env)
        rows, capture = [], {}

        def record(result):
            index = len(rows)
            summary = compact(adapter, result, index)
            obs = result['observation']
            if adapter_type is RGBDAdapter:
                summary['projection'] = {
                    camera: back_project(obs, camera, 512, 512).tolist()
                    for camera in SENSOR_CAMERAS
                }
            if index in samples:
                capture.update({f'{index}_{key}': value.copy() for key, value in obs.items()})
                capture[f'{index}_language'] = np.array(summary['language'])
            rows.append(summary)
            return result

        record(initial)
        if action_path is None:
            step = adapter.step
            def traced_step(action):
                return record(step(action))

            adapter.step = traced_step
            if overhead:
                action_path = approach_from_above(adapter)
            else:
                action_path, _ = fixture(adapter, initial, 'D07')
            # Move the wrist throughout the freeze window and past recovery.
            for i in range(28):
                action = [0, .18 if (i // 8) % 2 == 0 else -.18, 0, 0, 0, .10, -1]
                result = adapter.step(np.asarray(action, dtype=np.float32))
                action_path.append(action)
                if result['terminated'] or result['truncated']:
                    break
            adapter.step = step
        else:
            for action in action_path:
                result = record(adapter.step(np.asarray(action, dtype=np.float32)))
                if result['terminated'] or result['truncated']:
                    break
        return dict(reset=initial['environment_reproducibility'], frames=rows, actions=actions), action_path, capture
    finally:
        adapter.close()


def compare(official, rgbd):
    assert official['reset'] == rgbd['reset'], 'reset'
    assert official['actions'] == rgbd['actions'], 'actions'
    assert len(official['frames']) == len(rgbd['frames']), 'length'
    rgb_mismatches = []
    for a, b in zip(official['frames'], rgbd['frames']):
        assert all(a[key] == b[key] for key in ('events', 'trigger_step', 'decision', 'language')), a['index']
        for key, value in a['hashes'].items():
            if b['hashes'][key] != value:
                assert key.endswith('_image'), (a['index'], key)
                rgb_mismatches.append([a['index'], key])
    return rgb_mismatches


def compare_live_frames(base, variant, indices):
    rgb_mismatches = []
    for index in indices:
        assert base[index]['hashes'].keys() == variant[index]['hashes'].keys()
        for key, value in base[index]['hashes'].items():
            if variant[index]['hashes'][key] != value:
                assert key.endswith('_image'), (index, key)
                rgb_mismatches.append([index, key])
    return rgb_mismatches


def check_d07(base, d07):
    step = d07[-1]['trigger_step']
    assert step is not None, 'D07 fixture did not trigger'
    assert any(e['event'] == 'dynamic_camera_offset' for e in d07[-1]['events'])
    live_mismatches = compare_live_frames(base, d07, range(step + 1))
    for camera in CAMERAS:
        for suffix in SENSOR_SUFFIXES:
            key = camera + suffix
            assert d07[step + 1]['hashes'][key] != base[step + 1]['hashes'][key], ('D07 move', key)
    for camera in SENSOR_CAMERAS:
        assert d07[step + 1]['projection'][camera] != base[step + 1]['projection'][camera]
    return {'trigger_step': step, 'rgb_vs_base_live_mismatches': live_mismatches}


def check_d10(base, d10):
    step = d10[-1]['trigger_step']
    assert step is not None, 'D10 fixture did not trigger'
    assert any(e['event'] == 'frame_freeze' for e in d10[-1]['events'])
    resume = next((i for i in range(step + 1, len(d10))
                   if d10[i]['frame_ids'] != d10[step]['frame_ids']), None)
    assert resume is not None and resume > step + 1, 'D10 incomplete freeze window'
    live_mismatches = compare_live_frames(base, d10, [*range(step + 1), *range(resume, len(d10))])
    for camera in CAMERAS:
        for suffix in SENSOR_SUFFIXES:
            key = camera + suffix
            assert all(d10[i]['hashes'][key] == d10[step]['hashes'][key]
                       for i in range(step + 1, resume)), ('D10 freeze', key)
    assert all(d10[i]['projection'] == d10[step]['projection'] for i in range(step + 1, resume))
    assert d10[resume]['projection'] == base[resume]['projection']
    assert d10[step]['hashes']['robot0_eef_pos'] != d10[resume - 1]['hashes']['robot0_eef_pos']
    return {'trigger_step': step, 'resume_frame': resume, 'freeze_frames': resume - step - 1,
            'rgb_vs_base_live_mismatches': live_mismatches}


def verify(report):
    official, rgbd = report['official'], report['rgbd']
    checks = report['checks']
    for case in CASES:
        checks[case] = {'rgb_mismatches': compare(official[case], rgbd[case])}
    base = rgbd['BASE']['frames']
    assert all(run['actions'] == rgbd['BASE']['actions'] for run in rgbd.values()), 'actions vs BASE'
    checks['D07'].update(check_d07(base, rgbd['D07']['frames']))
    checks['D10'].update(check_d10(base, rgbd['D10']['frames']))
    duration = official['D10']['reset']['perturbation_plan']['event_duration_steps']
    assert checks['D10']['freeze_frames'] == duration, ('D10 duration', duration)
    report['mechanisms_passed'] = True
    report['strict_rgb_equal'] = not any(
        check['rgb_mismatches'] or check.get('rgb_vs_base_live_mismatches') for check in checks.values()
    )
    report['rgb_review_required'] = not report['strict_rgb_equal']
    report.pop('error', None)


def run(manifest, rows, output, save_host, overhead):
    official, rgbd, checks, captures = {}, {}, {}, {}
    report = {'configuration': list(rows.values()), 'overhead_approach': overhead,
              'checks': checks, 'official': official, 'rgbd': rgbd}
    npz = output.with_suffix('.npz')
    try:
        official['D07'], path, _ = drive(
            manifest, rows['D07'], LiberoEnvironmentAdapter, None, {}, overhead=overhead)
        gc.collect()
        for case in ('D10', 'BASE'):
            official[case], _, _ = drive(manifest, rows[case], LiberoEnvironmentAdapter, path, {})
            gc.collect()
        assert all(run['reset']['initial_state_fingerprint'] ==
                   official['BASE']['reset']['initial_state_fingerprint'] for run in official.values())
        d07 = official['D07']['frames'][-1]['trigger_step']
        d10 = official['D10']['frames'][-1]['trigger_step']
        assert d07 is not None and d10 is not None, ('official did not trigger', d07, d10)
        duration = official['D10']['reset']['perturbation_plan']['event_duration_steps']
        samples = sorted({0, d07, d07 + 1, d10, d10 + 1, d10 + duration, d10 + duration + 1})
        report['samples'] = samples if save_host else []
        for case in CASES:
            rgbd[case], _, captures[case] = drive(
                manifest, rows[case], RGBDAdapter, path, samples if save_host else {})
            gc.collect()
        verify(report)
        if save_host:
            np.savez(npz, **{f'{case}_{key}': value for case, frames in captures.items()
                            for key, value in frames.items()})
    except (AssertionError, ValueError, RuntimeError) as exc:
        report.update(mechanisms_passed=False, error=f'{type(exc).__name__}: {exc}')
    finally:
        output.write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('matrix', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('task', type=int)
    parser.add_argument('seed', type=int)
    parser.add_argument('--save-host', action='store_true')
    parser.add_argument('--overhead', action='store_true')
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    chosen = {r['case_id']: r for r in matrix['runs']
              if r['seed'] == args.seed and r['base_task_id'] == args.task}
    assert set(chosen) == set(CASES)
    manifest = TaskManifest.load(os.environ['LIBERO_REMOTE_TASK_MANIFEST'])
    assert manifest.sha256 == matrix['manifest_sha256']
    report = run(manifest, chosen, args.output, args.save_host, args.overhead)
    print(args.task, args.seed, {
        'mechanisms_passed': report.get('mechanisms_passed', False),
        'rgb_review_required': report.get('rgb_review_required'),
        'details': report.get('error', report['checks']),
    }, flush=True)
