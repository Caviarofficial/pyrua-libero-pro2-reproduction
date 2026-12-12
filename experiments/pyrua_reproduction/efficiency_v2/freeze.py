"""Preregister the exact four-pair experiment before inspecting online outcomes."""
import hashlib
import json
import os
from pathlib import Path
import random

ROOT=Path(os.environ['PYRUA_PILOT_ROOT'])
BASE=Path(os.environ['PYRUA_BASELINE_ROOT'])
WORK=Path('/home/caviar/agentic robot')
REPORT=WORK/'reports/pyrua-efficiency-v2'
for filename in ['offline-gate.json','entry-qualification.json','scene-qualification.json','isolation-qualification.json']:
    assert json.loads((REPORT/filename).read_text())['passed'],filename
if (ROOT/'allocation.json').exists():
    raise RuntimeError('Already allocated; never overwrite preregistration')
randomizer=random.Random(20261211)
orders=[['B','H'],['H','B'],['B','H'],['H','B']]
randomizer.shuffle(orders)
instances=[('libero_object_swap',0,5,'long_tail_task_family'),
           ('libero_10_swap',0,5,'long_tail_task_family'),
           ('libero_spatial_swap',0,5,'ordinary_task_family'),
           ('libero_object_swap',2,5,'ordinary_task_family')]
rows=[]
for block,((suite,task,seed,stratum),order) in enumerate(zip(instances,orders)):
    for j,condition in enumerate(order):
        rows.append(dict(index=len(rows),block=block,order_in_block=j,condition=condition,
                         suite=suite,task=task,seed=seed,stratum=stratum))
allocation=dict(rows=rows,randomization_seed=20261211,
                history_scope='New seeds relative to formal-v2, old C_post and this candidate development. Same task families were reviewed. No claim of globally unseen instances.',
                decision_rules=dict(all_four_pairs_success=True,wall_reduction_min=.10,total_requests_saved_min=2,
                                    ordinary_max_extra_requests=1,ordinary_max_time_increase=.10,
                                    stop_on_B_success_H_failure=True),
                model='gpt-6-astra',reasoning='high',request_budget=40,wall_budget_s=7200,step_budget=10000,
                technical_attempts_per_arm=3,normal_failures_retried=False,
                primary_wall='dispatcher wall including service startup; native total and policy wall also reported')
(ROOT/'allocation.json').write_text(json.dumps(allocation,indent=2)+'\n')
sources={}
for folder in [ROOT/'candidate-src',WORK/'experiments/pyrua_reproduction/efficiency_v2']:
    for path in folder.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
for path in [ROOT/'allocation.json',*[REPORT/f for f in ['offline-gate.json','entry-qualification.json','scene-qualification.json','isolation-qualification.json']]]:
    sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
gate=dict(passed=True,source_hashes=sources,baseline_acceptance=str(BASE/'acceptance-report.json'),
          scope='Exactly four preregistered pairs. Expansion conditional on frozen thresholds.')
(ROOT/'acceptance-report.json').write_text(json.dumps(gate,indent=2)+'\n')
(REPORT/'pilot-acceptance.json').write_text(json.dumps(gate,indent=2)+'\n')
(REPORT/'allocation.json').write_text(json.dumps(allocation,indent=2)+'\n')
print([(x['condition'],x['suite'],x['task'],x['seed']) for x in rows])
