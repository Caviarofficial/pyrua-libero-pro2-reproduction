"""Model-free matched-action qualification for the six new held-out tasks."""
import argparse
import gc
import hashlib
import json
import os
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
from libero_remote.environment.libero import LiberoEnvironmentAdapter
from libero_remote.environment.task_manifest import TaskManifest
from robosuite.utils.binding_utils import MjSim

from .dual_acceptance import read_sample
from .environment import DualResolutionAdapter
from .long_acceptance import approach_from_above
from .perturbation_check import fixture, start_observing
from .sensor import CAMERAS, back_project, camera_frame

SUITES = {'libero_spatial': (0, 8), 'libero_object': (1, 8), 'libero_goal': (3, 6)}
CASES = ('BASE', 'D07', 'D10')
SEEDS = ((142, 0), (143, 1))
ALLOCATION_SEED = 20261213


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def make_matrix(manifest, output):
    split_path = manifest.path.with_name('benchmark_split_v1.json')
    split_raw = split_path.read_bytes().replace(b'\r\n', b'\n')
    split = json.loads(split_raw)
    blocks = []
    rng = random.Random(ALLOCATION_SEED)
    for suite, ids in SUITES.items():
        assert set(ids) == set(split['splits']['test'][suite])
        for task in ids:
            for seed, init in SEEDS:
                cases = list(CASES)
                rng.shuffle(cases)
                block = []
                for case in cases:
                    item = manifest.require(suite, task, case)
                    block.append(dict(suite=suite, base_task_id=task, case_id=case, split='held_out',
                                      seed=seed, init_state_id=init, max_steps=item['max_steps'],
                                      bddl_sha256=item['bddl_sha256']))
                blocks.append(block)
    rng.shuffle(blocks)
    rows = [row for block in blocks for row in block]
    for i, row in enumerate(rows, 1):
        row['order'] = i
    assert len(rows) == 36
    write(output / '36回合清单.json', dict(task_manifest_version=manifest.version,
          manifest_sha256=manifest.sha256, split_version=split['split_version'],
          split_sha256=hashlib.sha256(split_raw).hexdigest(), allocation_seed=ALLOCATION_SEED,
          scope='mechanical qualification only', runs=rows))
    return blocks


def open_env(adapter, manifest, row):
    suite, task, case = (row[k] for k in ('suite', 'base_task_id', 'case_id'))
    return adapter.create(dict(suite=suite, task_id=task, variant=case, seed=row['seed'],
        init_state_id=row['init_state_id'], camera_names=list(CAMERAS.values()),
        camera_width=1024, camera_height=1024, max_steps=row['max_steps'], control_mode='relative',
        _bddl_path=str(manifest.resolve_bddl(suite, task, case))))


def run_path(manifest, row):
    for overhead in (False, True):
        adapter = LiberoEnvironmentAdapter()
        try:
            initial = open_env(adapter, manifest, row)
            if overhead:
                path = approach_from_above(adapter)
            else:
                step = adapter.step

                def compact_step(action):
                    reply = step(action)
                    obs = reply['observation']
                    return dict(observation={'robot0_eef_pos': obs['robot0_eef_pos']},
                                terminated=reply['terminated'], truncated=reply['truncated'])

                adapter.step = compact_step
                path, _ = fixture(adapter, initial, 'D07')
                adapter.step = step
            audit = adapter._env.env.perturbation_runtime.diagnostics()
            if audit['trigger_step'] is not None:
                for i in range(30):
                    # Keep the gripper open and change wrist view through recovery.
                    action = [0, .18 if (i // 8) % 2 == 0 else -.18, 0, 0, 0, .10, -1]
                    current = adapter.step(np.asarray(action, dtype=np.float32))
                    path.append(action)
                    assert not (current['truncated'] or current['terminated'])
                return path, 'overhead' if overhead else 'official-anchor'
        finally:
            adapter.close()
    raise AssertionError('D07 scripted approach did not reach the official trigger')


def summarize(adapter, reply):
    obs = reply['observation']
    env = adapter._env.env
    audit = env.perturbation_runtime.diagnostics()
    sim = env.sim
    return dict(
        trigger=audit['trigger_step'], events=audit['events'], duration=audit['event_duration_steps'],
        state={k: np.asarray(getattr(sim.data,k)).tolist() for k in ('qpos','qvel','ctrl')},
        proprio={k:v.tolist() for k,v in obs.items() if k.startswith('robot0_eef') or 'gripper_qpos' in k},
        goals=reply.get('goal_predicate_progress', reply.get('info', {}).get('goal_predicate_progress')),
        decision={k:reply[k] for k in ('success','terminated','truncated','reward') if k in reply},
    )


def raster_delta(a, b):
    if np.array_equal(a, b):
        return None
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return [int(np.count_nonzero(delta.any(axis=2))), int(delta.max())]


def record_renders(captured):
    render=MjSim.render

    def observe(sim,width=None,height=None,**kwargs):
        result=render(sim,width,height,**kwargs)
        name=kwargs.get('camera_name')
        if kwargs.get('depth') and name in CAMERAS.values() and width==height and width in (256,1024):
            i=sim.model.camera_name2id(name)
            captured[name,width]=(result[0].copy(),result[1].copy(),sim.data.cam_xpos[i].copy(),
                sim.data.cam_xmat[i].reshape(3,3).copy(),float(sim.model.cam_fovy[i]),
                *(sim.model.stat.extent*getattr(sim.model.vis.map,k) for k in ('znear','zfar')))
        return result

    return patch.object(MjSim,'render',observe)


def native_geometry(captured, obs):
    """Check the originating MuJoCo readout and its independent OpenGL rays."""
    largest = 0.
    differences = []
    for camera,name in CAMERAS.items():
        for size in (256,1024):
            low = size == 256
            rgb, depth, meta = camera_frame(obs,camera,policy=low)
            raw_rgb,raw_depth,origin,rotation,fovy,near,far=captured[name,size]
            delta = raster_delta(raw_rgb[::-1],rgb)
            if delta:
                differences.append([camera,size,*delta])
            assert np.array_equal(raw_depth[::-1],depth[:,:,0]),(camera,size,'native source depth')
            focal=.5*size/np.tan(np.deg2rad(fovy)/2)
            assert np.allclose(meta['intrinsic_K'],[[focal,0,size/2],[0,focal,size/2],[0,0,1]])
            assert np.allclose(meta['extrinsic_cam2world'][:3,:3],rotation @ np.diag([1,-1,-1]))
            assert np.allclose(meta['extrinsic_cam2world'][:3,3],origin)
            assert np.allclose((meta['depth_near'],meta['depth_far']),(near,far))
            for rf,cf in ((.3,.45),(.5,.5),(.68,.57)):
                row,col=int(rf*size),int(cf*size)
                z=near/(1-float(raw_depth[size-1-row,col])*(1-near/far))
                ray=np.array([(col-size/2)/focal,(size/2-row)/focal,-1.])
                expected=origin+rotation@(ray*z)
                actual=back_project(obs,camera,row,col,policy=low)
                largest=max(largest,float(np.linalg.norm(actual-expected)))
    assert largest < .002, ('native projection',largest)
    return largest,differences


def track(manifest,row,path,capture):
    case=row['case_id']
    reference=LiberoEnvironmentAdapter()
    official=[]
    rasters=[]
    try:
        initial=open_env(reference,manifest,row)
        actions=start_observing(reference._env.env)
        for step in range(len(path)+1):
            reply = reference.step(np.asarray(path[step-1],dtype=np.float32)) if step else initial
            official.append(summarize(reference,reply))
            rasters.append({k:reply['observation'][k+'_image'].copy() for k in CAMERAS.values()})
        reset=initial['environment_reproducibility']
    finally:
        reference.close()
    target=official[-1]['trigger']
    if case != 'BASE':
        assert target is not None, (row,'official did not trigger')
    resume=target+official[-1]['duration']+1 if case=='D10' else None
    if resume is not None:
        assert resume < len(official), (row,'missing resume frame')
    captures = {'BASE':{0, min(20,len(path))},'D07':{0,(target or 0)+1},
                'D10':{target or 0,(target or 0)+1,resume or 0}}[case]
    adapter=DualResolutionAdapter()
    differences=[]
    direct_diffs=[]
    frames=[]
    sample_errors=[]
    rendered={}
    try:
        with record_renders(rendered):
            initial=open_env(adapter,manifest,row)
        assert initial['environment_reproducibility']==reset
        bridge_actions=start_observing(adapter._env.env)
        for step in range(len(path)+1):
            with record_renders(rendered):
                reply = adapter.step(np.asarray(path[step-1],dtype=np.float32)) if step else initial
            sample=summarize(adapter,reply)
            assert sample==official[step], (row,step,'official vs dual physical/event/goal mismatch')
            obs=reply['observation']
            for name,image in rasters[step].items():
                delta=raster_delta(image,obs[name+'_image'])
                if delta:
                    differences.append([step,name,*delta])
            sensors=read_sample(obs)
            frames.append(dict(sample,sensors=sensors))
            if step in captures:
                np.savez(capture/f'{case}-{step:03}.npz', **obs)
                if resume is None or not target<step<resume:
                    error,jitter=native_geometry(rendered,obs)
                    sample_errors.append(error)
                    direct_diffs.extend([[step,*v] for v in jitter])
        assert bridge_actions==actions
    finally:
        adapter.close()
    return dict(reset=reset,trigger=target,resume=resume,frames=frames,captures=sorted(captures),actions=actions,
                official_rgb_differences=differences,native_rgb_differences=direct_diffs,
                max_native_projection_error_m=max(sample_errors))


def verify(runs):
    base,move,freeze=(runs[c] for c in CASES)
    m,f,res=move['trigger'],freeze['trigger'],freeze['resume']
    assert base['trigger'] is None and res-f-1==24
    assert all(run['reset']['initial_state_fingerprint']==base['reset']['initial_state_fingerprint']
               for run in runs.values())
    assert [e['event'] for e in move['frames'][-1]['events']]==['dynamic_camera_offset']
    assert [e['event'] for e in freeze['frames'][-1]['events']]==['frame_freeze']
    cross_differences=[]
    drifts={}
    for case, run in runs.items():
        assert run['actions']==base['actions'],case
        drifts[case]={k:0. for k in ('qpos','qvel','ctrl','robot0_eef_pos')}
        for i,frame in enumerate(run['frames']):
            refer=base['frames'][i]
            assert all(frame[k]==refer[k] for k in ('goals','decision')), (case,i,'cross goals')
            pairs={k:(frame['state'][k],refer['state'][k]) for k in ('qpos','qvel','ctrl')}
            pairs['robot0_eef_pos']=(frame['proprio']['robot0_eef_pos'],refer['proprio']['robot0_eef_pos'])
            for label,(a,b) in pairs.items():
                diff=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
                drifts[case][label]=max(diff,drifts[case][label])
                if case!='D07' or i<=m:
                    assert diff==0.,(case,i,label,diff)
            for key,sensor in frame['sensors'].items():
                if case=='D10' and f<i<res:
                    assert sensor==run['frames'][f]['sensors'][key], (case,i,key)
                elif case=='D07' and i>m:
                    ref=refer['sensors'][key]
                    assert sensor['frame']==ref['frame']
                    assert sensor['pose']!=ref['pose']
                    assert all(sensor[k]!=ref[k] for k in ('rgb','depth','calibration','projection')), (case,i,key)
                else:
                    ref=refer['sensors'][key]
                    assert all(sensor[k]==ref[k] for k in sensor if k!='rgb'), (case,i,key)
                    if sensor['rgb']!=ref['rgb']:
                        cross_differences.append([case,i,key])
    assert freeze['frames'][f]['proprio']!=freeze['frames'][res-1]['proprio']
    return cross_differences,drifts


def main(output,captures,only=None):
    manifest=TaskManifest.load(os.environ['LIBERO_REMOTE_TASK_MANIFEST'])
    output.mkdir(parents=True,exist_ok=True)
    captures.mkdir(parents=True,exist_ok=True)
    blocks=make_matrix(manifest,output)
    for block in blocks:
        r=block[0]
        key=f"{r['suite']}-t{r['base_task_id']}-s{r['seed']}"
        if only and key not in only:
            continue
        try:
            folder=captures/key
            folder.mkdir(exist_ok=True)
            path,method=run_path(manifest,next(x for x in block if x['case_id']=='D07'))
            runs={}
            for row in block:
                runs[row['case_id']]=track(manifest,row,path,folder)
                gc.collect()
            diffs,drifts=verify(runs)
            report=dict(passed=True,rows=block,fixture=method,actions=path,runs=runs,
                        cross_condition_rgb_differences=diffs,cross_condition_state_drifts=drifts)
            print(key,'PASS',*(runs[k]['trigger'] for k in CASES),flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            report=dict(passed=False,rows=block,error=repr(exc))
            print(key,'FAIL',repr(exc),flush=True)
        write(output/(key+'.json'),report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('captures',type=Path)
    parser.add_argument('--only',nargs='+')
    args=parser.parse_args()
    main(args.output,args.captures,args.only)
