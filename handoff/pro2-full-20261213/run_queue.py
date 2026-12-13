"""Execute only evidence-qualified rows, retaining per-attempt receipts."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

from plan import content_hash, select_rows

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def dump(path,data):
    partial=path.with_suffix('.tmp')
    partial.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    partial.replace(path)


def accepted(folder,row):
    transport=read(folder/'transport-report.json')
    assert transport['transport_passed'] and transport['completed_receipts']==transport['forwarded_attempts']
    raw=[json.loads(line) for line in (folder/'episode/pro2-events.jsonl').open()]
    boot=raw[0]
    assert (boot['suite'],boot['task_id'],boot['seed'],boot['init_state_id'],boot['variant'],boot['max_steps'],
            boot['prefix_steps'])==(row['suite'],row['base_task_id'],row['seed'],row['init_state_id'],
                                      row['case_id'],row['max_steps'],0)
    obs=[x for x in raw if x['event']=='observation']
    assert obs[0]['reproducibility']['initial_state_fingerprint']==row['initial_state']
    end,=[x for x in raw if x['event'] in {'official_outcome','official_nonterminal_stop'}]
    steps=end['step_count']
    assert 0<=steps<=row['max_steps'] and [x['step'] for x in obs]==list(range(steps+1))
    play=read(folder/'episode/result.json')
    assert play['env_steps_total']==steps and play['environment_success']==end['success']
    if end['event']=='official_outcome':
        assert end['last_request_id']==obs[-1]['request_id']
        assert end['truncated'] is False or steps==row['max_steps']
        assert end['terminated'] or end['truncated']
    else:
        assert not end['success'] and play['status'] in {'completed','timeout','call_budget'}
    receipts=[x['usage'] for x in map(json.loads,(folder/'requests.jsonl').open()) if x['event']=='response_completed']
    assert len(receipts)==transport['completed_receipts']
    assert all(type(u.get('input_tokens')) is int and type(u.get('output_tokens')) is int for u in receipts)
    return dict(row,out_dir=str(folder),success=end['success'],steps=steps,stop=end.get('status',play['status']),
                receipt=end,trigger=obs[-1]['audit'].get('trigger_step'),calls=len(receipts),
                input_tokens=sum(x['input_tokens'] for x in receipts),
                cached_input_tokens=sum((x.get('input_tokens_details') or {}).get('cached_tokens',0) for x in receipts),
                output_tokens=sum(x['output_tokens'] for x in receipts))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('plan',type=Path)
    p.add_argument('gate',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--stage',type=int,nargs='+',required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--row-file',type=Path,help='Only submit listed row IDs, in frozen plan order')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    plan,gate=read(args.plan),read(args.gate)
    sha=content_hash(args.plan)
    assert gate['plan_sha256']==sha and gate['manifest_sha256']==plan['task_manifest_sha256']
    with urlopen(os.environ['PYRUA_PRO2_URL']+'/v1/tasks',timeout=15) as reply:
        catalog=json.load(reply)
    assert catalog['task_manifest_sha256']==plan['task_manifest_sha256']
    live={(r['suite'],r['task_id'],r['case_id']):r for r in catalog['tasks']}
    ledger=args.output/'ledger.json'
    results=read(ledger) if ledger.exists() else {'plan_sha256':sha,'rows':{}}
    assert results['plan_sha256']==sha
    selected=[r for r in select_rows(plan,args.row_file) if r['stage'] in args.stage and r['id'] not in results['rows']]
    unqualified=sum(row['id'] not in gate['rows'] for row in selected)
    selected=[r for r in selected if r['id'] in gate['rows']]
    qualified=[]
    for row in selected:
        key=row['id']
        proof=gate['rows'][key]
        approved=live[row['suite'],row['base_task_id'],row['case_id']]
        assert all(approved.get(k)==row[k] for k in ('max_steps','bddl_sha256'))
        evidence=(args.gate.parent/proof['evidence']).resolve()
        evidence.relative_to(args.gate.parent.resolve())
        assert content_hash(evidence)==proof['evidence_sha256']
        qualified.append(dict(row,initial_state=proof['initial_state']))
    if args.dry_run:
        print(json.dumps(dict(ready=len(qualified),awaiting_evidence=unqualified,
                              registered=len(results['rows']),next_ids=[r['id'] for r in qualified[:args.limit]])))
        return
    if not qualified:
        print('No new evidence-qualified rows')
        return
    args.output.mkdir(parents=True,exist_ok=True)
    for row in qualified[:args.limit]:
        key=row['id']
        folder=args.output/key
        folder.mkdir(exist_ok=True,parents=True)
        for source in sorted(folder.glob('attempt-*/transport-report.json')):
            try:
                results['rows'][key]=accepted(source.parent,row)
            except (AssertionError,KeyError,ValueError,FileNotFoundError):
                continue
            dump(ledger,results)
            break
        if key in results['rows']:
            continue
        old=len(list(folder.glob('attempt-*')))
        for index in range(old+1,3):
            attempt=folder/f'attempt-{index:02}'
            env=dict(os.environ,PYRUA_PRO2_VARIANT=row['case_id'],
                PYRUA_PRO2_INIT_STATE_ID=str(row['init_state_id']),
                PYRUA_PRO2_MAX_STEPS=str(row['max_steps']),
                PYRUA_PRO2_EXPECTED_INITIAL_STATE=row['initial_state'])
            cmd=[sys.executable,'-m','experiments.pyrua_reproduction.pro2_bridge.model_runtime',
                 'B','--suite',row['suite'],'--task',str(row['base_task_id']),
                 '--seed',str(row['seed']),'--out',str(attempt.resolve())]
            print(datetime.now().astimezone().isoformat(),key,'attempt',index,flush=True)
            with (folder/f'attempt-{index:02}.log').open('w') as log:
                proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if proc.returncode==0:
                try:
                    results['rows'][key]=accepted(attempt,row)
                except (AssertionError,KeyError,ValueError,FileNotFoundError) as exc:
                    print('AUDIT_PENDING',key,repr(exc),flush=True)
                    break
                dump(ledger,results)
                print('REGISTERED',key,flush=True)
                break
        else:
            print('TECHNICAL_PENDING',key,flush=True)


if __name__=='__main__':
    main()
