"""Model-free acceptance of selected Pro2.0 cases, with audit-only scripted fixtures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from libero_remote.environment.libero import LiberoEnvironmentAdapter
from libero_remote.environment.task_manifest import TaskManifest
from libero.libero.envs import nonphysical_perturbations as perturbation

from .environment import RGBDAdapter

CASES = {
    'S01': ('libero_spatial', 8), 'S05': ('libero_spatial', 8),
    'S11': ('libero_spatial', 8), 'S12': ('libero_spatial', 0),
    'S15': ('libero_spatial', 8), 'S17': ('libero_spatial', 0),
    'S20': ('libero_spatial', 0), 'S21': ('libero_spatial', 0),
    'D01': ('libero_spatial', 0), 'D02': ('libero_object', 1),
    'D04': ('libero_object', 1), 'D05': ('libero_spatial', 0),
    'D14': ('libero_object', 8), 'D18': ('libero_object', 1),
    'D21': ('libero_spatial', 0),
}
CAMERAS = ('agentview', 'robot0_eye_in_hand')


class AuditRGBDAdapter(RGBDAdapter):
    supported_cases = set(CASES) | {'BASE'}


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def create(adapter, manifest, suite, task, case, size):
    spec = dict(suite=suite, task_id=task, variant=case, seed=142, init_state_id=0,
                camera_names=list(CAMERAS), camera_width=size, camera_height=size,
                max_steps=manifest.require(suite, task, case)['max_steps'],
                control_mode='relative', _bddl_path=str(manifest.resolve_bddl(suite, task, case)))
    return adapter.create(spec)


def start_observing(env):
    runtime = env.perturbation_runtime
    transform = runtime.transform_action
    actions = []

    def trace(action, step):
        effective = transform(action, step)
        actions.append({'step': step, 'requested': np.asarray(action).tolist(),
                        'effective': np.asarray(effective).tolist()})
        return effective
    runtime.transform_action = trace
    return actions


def anchor_targets(env):
    goals = list(perturbation._goal_path_anchor_candidates(env))
    runtime = env.perturbation_runtime
    anchor = perturbation._configured_trigger_anchor(env, runtime.plan.params)
    if goals:
        name, position, _, recv = goals[0]
        return name, np.array(position), None if recv is None else np.array(recv), anchor
    names = perturbation._goal_interaction_targets(env)
    if not names:
        return None, None, None, anchor
    return names[0], perturbation._entity_pose(env, names[0])[0].copy(), None, anchor


def fixture(adapter, initial, case):
    """Drive genuine robot actions using fixture geometry solely to reach trigger phases."""
    env = adapter._env.env
    runtime = env.perturbation_runtime
    name, target, receiver, anchor = anchor_targets(env)
    target = np.array(target) if target is not None else None
    if target is None:
        return [], {'error': 'no fixture target'}
    if anchor is not None and case not in {'D02', 'D18'}:
        target = np.array(anchor)
    grasp_offset = np.array([.034, 0, .032] if case == 'D05' and 'bowl' in name else [0, 0, .008])
    path = []
    frames = [initial]
    initial_object = perturbation._entity_pose(env, name)[0].copy()
    held = case in {'D02', 'D18'} or (case == 'D05' and anchor is None)
    def send(action):
        array = np.asarray(action, dtype=np.float32)
        frames.append(adapter.step(array))
        path.append(array.tolist())
        return frames[-1]['terminated'] or frames[-1]['truncated']
    def move(xyz, gripper, budget, *, until_trigger=False):
        for _ in range(budget):
            eef = np.asarray(env.sim.data.site_xpos[env.robots[0].eef_site_id])
            delta = np.array(xyz) - eef
            action = np.r_[np.clip(delta / .038, -.75, .75), [0, 0, 0, gripper]]
            done = send(action)
            if done or (until_trigger and runtime.diagnostics()['trigger_step'] is not None):
                return
            if np.linalg.norm(delta) < .010:
                return
    move(target + [0, 0, .16], -1., 35, until_trigger=not held)
    if runtime.diagnostics()['trigger_step'] is None:
        if held:
            move(target + grasp_offset, -1., 42)
            for _ in range(14):
                if send([0, 0, 0, 0, 0, 0, 1]):
                    break
            if not (frames[-1]['terminated'] or frames[-1]['truncated']):
                move(target + [0, 0, .15], 1., 30)
            if receiver is not None and not (frames[-1]['terminated'] or frames[-1]['truncated']):
                move(receiver + [0, 0, .11], 1., 48)
        else:
            move(target + [0, 0, .05], -1., 34, until_trigger=True)
    for i in range(runtime.event_duration_steps + 3 if case == 'D04' else 7):
        if frames[-1]['terminated'] or frames[-1]['truncated']:
            break
        if send([.15 * (-1)**i, .07, 0, 0, 0, 0, 1 if held else -1]):
            break
    rest = perturbation._entity_pose(env, name)[0].copy()
    return (path, {'target': name, 'target_start': initial_object.tolist(),
                   'target_end': rest.tolist(),
                   'eef_end': frames[-1]['observation']['robot0_eef_pos'].tolist()})


def compact(adapter, result, index):
    env = adapter._env.env
    audit = env.perturbation_runtime.diagnostics()
    frame_ids = {k:int(v[27]) for k,v in result['observation'].items()
                 if k.endswith('_calibration_depth')}
    return dict(index=index, frame_ids=frame_ids, hashes={k:digest(v) for k,v in result['observation'].items()},
                events=audit['events'], trigger_step=audit['trigger_step'],
                language=result.get('info', {}).get('language_instruction', result.get('language_instruction')),
                decision={k:result[k] for k in ('success','terminated','truncated','reward') if k in result})


def run(manifest, case, suite, task, output, size):
    rgb = LiberoEnvironmentAdapter()
    rgbd = AuditRGBDAdapter()
    baseline = AuditRGBDAdapter()
    evidence = {'case':case,'suite':suite,'task':task,'seed':142,'init_state_id':0,'resolution':size}
    rgb_rows, rgbd_rows, base_rows = [], [], []
    raster_indices = {'D01': {16}, 'D05': {20, 58}}.get(case, set()) if size == 1024 else set()
    raster_ref = {}
    differences = []
    try:
        initial = create(rgb, manifest, suite, task, case, size)
        state = initial['environment_reproducibility']
        requested = start_observing(rgb._env.env)
        if case.startswith('D'):
            # Capture compact evidence only, so full resolution does not accumulate in memory.
            original_step = rgb.step
            def observed(action):
                result = original_step(action)
                if len(rgb_rows) in raster_indices:
                    raster_ref[len(rgb_rows)] = {k:v.copy() for k,v in result['observation'].items()
                                                 if k.endswith('_image')}
                rgb_rows.append(compact(rgb, result, len(rgb_rows)))
                return {'observation': {'robot0_eef_pos':result['observation']['robot0_eef_pos']},
                        'terminated': result['terminated'], 'truncated':result['truncated']}
            rgb_rows.append(compact(rgb, initial, 0))
            with patch.object(rgb, 'step', observed):
                path, motion = fixture(rgb, initial, case)
            evidence['fixture'] = motion
        else:
            path = [[.14 * (-1)**i, .12, 0, 0, 0, 0, -1] for i in range(9)]
            rgb_rows.append(compact(rgb, initial, 0))
            for i, action in enumerate(path,1):
                rgb_rows.append(compact(rgb, rgb.step(np.asarray(action,dtype=np.float32)), i))
        evidence['official_actions'] = requested
        rgb.close()

        trigger = rgb_rows[-1]['trigger_step']
        keep = sorted({0, min(2,len(path)), len(path)} |
                      ({trigger, trigger+1} if trigger is not None else set()))
        capture = {}
        for label, adapter, variant, rows in [
            ('case', rgbd, case, rgbd_rows), ('base', baseline, 'BASE', base_rows),
        ]:
            result = create(adapter, manifest, suite, task, variant, size)
            if label == 'case':
                evidence['same_reset'] = state == result['environment_reproducibility']
                ext_actions = start_observing(adapter._env.env)
            for i in range(len(path)+1):
                if i:
                    result = adapter.step(np.asarray(path[i-1],dtype=np.float32))
                rows.append(compact(adapter, result,i))
                if label == 'case' and i in raster_ref:
                    for k,a in raster_ref.pop(i).items():
                        b = result['observation'][k]
                        if not np.array_equal(a,b):
                            delta = np.abs(a.astype(np.int16)-b)
                            differences.append({'frame':i,'camera':k,'changed_pixels':int(np.any(delta,axis=-1).sum()),
                                                'max_channel_delta':int(delta.max())})
                if i in keep:
                    for k,v in result['observation'].items():
                        capture[f'{label}_{i}_{k}'] = v
                    language = result.get('info',{}).get('language_instruction',result.get('language_instruction',''))
                    capture[f'{label}_{i}_language'] = np.array(language)
                if result.get('terminated') or result.get('truncated'):
                    break
            adapter.close()
        evidence['same_effective_actions'] = requested == ext_actions
        evidence['aligned'] = len(rgb_rows)==len(rgbd_rows) and all(
            all(b['hashes'].get(k)==v for k,v in a['hashes'].items()) and
            all(a[k]==b[k] for k in ('events','trigger_step','decision','language'))
            for a,b in zip(rgb_rows,rgbd_rows))
        evidence['samples'] = keep
        evidence['rgb_differences'] = differences
        np.savez_compressed(output / (case+'.npz'), **capture)
    finally:
        for adapter in (rgb, rgbd, baseline):
            adapter.close()
        evidence.update(official=rgb_rows, rgbd=rgbd_rows, base=base_rows)
        (output/(case+'.json')).write_text(json.dumps(evidence,indent=2,default=str)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    parser.add_argument('--d05-fixture', choices=('planned-spatial8', 'catalog-object1'))
    args = parser.parse_args()
    if args.d05_fixture:
        CASES['D05'] = {'planned-spatial8': ('libero_spatial', 8),
                        'catalog-object1': ('libero_object', 1)}[args.d05_fixture]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = TaskManifest.load(os.environ['LIBERO_REMOTE_TASK_MANIFEST'])
    failures = []
    for case in args.cases:
        try:
            run(manifest, case, *CASES[case], args.output, args.size)
            status = json.loads((args.output/(case+'.json')).read_text())
            print(case, status.get('aligned'), status['rgbd'][-1]['trigger_step'], flush=True)
        except Exception as exc:
            failures.append(case)
            print(case, 'ERROR', type(exc).__name__, str(exc), flush=True)
    if failures:
        print('Incomplete:', failures, flush=True)
