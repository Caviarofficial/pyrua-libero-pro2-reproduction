"""Per-block model-free qualifier for the proven geometry path."""
import argparse
import json
import os
from pathlib import Path

from libero_remote.environment.task_manifest import TaskManifest
from experiments.pyrua_reproduction.pro2_bridge.heldout_acceptance import run_path,track,verify
from plan import content_hash


def main():
    p=argparse.ArgumentParser()
    p.add_argument('plan',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--stage',type=int,choices=(0,2),default=0)
    p.add_argument('--only',nargs=3,metavar=('SUITE','TASK','SEED'))
    args=p.parse_args()
    manifest=TaskManifest.load(os.environ['LIBERO_REMOTE_TASK_MANIFEST'])
    plan=json.loads(args.plan.read_text())
    assert manifest.sha256==plan['task_manifest_sha256']
    args.out.mkdir(exist_ok=True,parents=True)
    gate_path=args.out/'gate.json'
    gate=json.loads(gate_path.read_text()) if gate_path.exists() else {
        'plan_sha256':content_hash(args.plan),'manifest_sha256':manifest.sha256,'rows':{}}
    assert gate['plan_sha256']==content_hash(args.plan)
    blocks={}
    for row in plan['runs']:
        if row['stage']==args.stage:
            key=(row['suite'],str(row['base_task_id']),str(row['seed']))
            if args.only and tuple(args.only)!=key:
                continue
            blocks.setdefault(key,[]).append(row)
    assert blocks
    failures={}
    for key,rows in blocks.items():
        if all(row['id'] in gate['rows'] for row in rows):
            continue
        assert {row['case_id'] for row in rows}=={'BASE','D07','D10'}
        tag='-'.join(key)
        try:
            path,method=run_path(manifest,next(row for row in rows if row['case_id']=='D07'))
            capture=args.out/'snapshots'/tag
            capture.mkdir(parents=True,exist_ok=True)
            runs={row['case_id']:track(manifest,row,path,capture) for row in rows}
            cross,drift=verify(runs)
            for run in runs.values():
                assert not run['native_rgb_differences']
                assert all(pixels<=32 and level<=1 for _,_,pixels,level in run['official_rgb_differences'])
            assert drift['D07']['robot0_eef_pos'] < .0005
            evidence=args.out/f'{tag}.json'
            evidence.write_text(json.dumps(dict(rows=rows,method=method,actions=path,runs=runs,
                cross_rgb=cross,drift=drift)))
            # Store hashes by row. Live preflight rechecks the initial state.
            for row in rows:
                run=runs[row['case_id']]
                gate['rows'][row['id']]=dict(initial_state=run['reset']['initial_state_fingerprint'],
                    evidence=evidence.name,evidence_sha256=content_hash(evidence),scope='same-action-verified')
            tmp=gate_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(gate,indent=2)+'\n')
            tmp.replace(gate_path)
            print('PASS',tag,flush=True)
        except Exception as exc:
            failures[tag]=repr(exc)
            print('PENDING',tag,repr(exc),flush=True)
    (args.out/'pending.json').write_text(json.dumps(failures,indent=2)+'\n')
    raise SystemExit(bool(failures))


if __name__=='__main__':
    main()
