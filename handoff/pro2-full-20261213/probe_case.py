"""Model-free official-vs-bridge trace for any published row and fixed fixture."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from libero_remote.environment.libero import LiberoEnvironmentAdapter
from libero_remote.environment.task_manifest import TaskManifest
from experiments.pyrua_reproduction.pro2_bridge.heldout_acceptance import open_env,summarize,raster_delta
from experiments.pyrua_reproduction.pro2_bridge.perturbation_check import start_observing
from experiments.pyrua_reproduction.pro2_bridge.dual_acceptance import read_sample
from catalog_server import CatalogDualAdapter
from plan import content_hash

CAMERAS=('agentview_image','robot0_eye_in_hand_image')


def probe(manifest,row,actions,scratch):
    original=LiberoEnvironmentAdapter()
    extended=CatalogDualAdapter()
    official=[]
    differences=[]
    candidate=[]
    try:
        for service,rgbd in ((original,False),(extended,True)):
            reply=open_env(service,manifest,row)
            reset=reply['environment_reproducibility']
            if rgbd:
                assert reset==first_reset
            else:
                first_reset=reset
            applied=start_observing(service._env.env)
            for step in range(len(actions)+1):
                if step:
                    reply=service.step(np.asarray(actions[step-1],dtype=np.float32))
                obs=reply['observation']
                data=summarize(service,reply)
                file=scratch/f'{step:04}.npz'
                if not rgbd:
                    np.savez_compressed(file,**{k:obs[k] for k in CAMERAS})
                    official.append(data)
                else:
                    assert data==official[step], ('official vs candidate state, event or verdict',step)
                    with np.load(file) as saved:
                        for cam in CAMERAS:
                            delta=raster_delta(saved[cam],obs[cam])
                            if delta:
                                differences.append([step,cam,*delta])
                    candidate.append(dict(data,sensors=read_sample(obs)))
                if reply.get('terminated') or reply.get('truncated'):
                    break
            if rgbd:
                assert applied==official_actions and len(candidate)==len(official)
            else:
                official_actions=applied
    finally:
        original.close()
        extended.close()
    last=official[-1]
    return dict(reset=first_reset,actual_trigger=last['trigger'],events=last['events'],rgb_differences=differences,
                effective_actions=official_actions,frames=candidate,
                dynamic_trigger_observed=row['case_kind']!='dynamic' or last['trigger'] is not None)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('plan',type=Path)
    p.add_argument('row_id')
    p.add_argument('actions',type=Path,help='JSON list of seven-number requested actions')
    p.add_argument('output',type=Path)
    a=p.parse_args()
    plan=json.loads(a.plan.read_text())
    row,=[x for x in plan['runs'] if x['id']==a.row_id]
    path=json.loads(a.actions.read_text())
    assert isinstance(path,list) and 0<len(path)<=row['max_steps']
    assert all(isinstance(x,list) and len(x)==7 and all(type(v) in (float,int) for v in x) for x in path)
    manifest=TaskManifest.load(os.environ['LIBERO_REMOTE_TASK_MANIFEST'])
    assert manifest.sha256==plan['task_manifest_sha256']
    a.output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=a.output) as directory:
        report=probe(manifest,row,path,Path(directory))
    payload=dict(row=row,plan_sha256=content_hash(a.plan),fixture_sha256=content_hash(a.actions),
                 result=report,scope='mechanical trace; per-mechanism geometry and timing review required')
    (a.output/'mechanical-report.json').write_text(json.dumps(payload)+'\n')
    print('Official trigger:',report['actual_trigger'])


if __name__=='__main__':
    main()
