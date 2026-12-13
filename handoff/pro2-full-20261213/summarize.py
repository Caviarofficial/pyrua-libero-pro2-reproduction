"""Always expose incomplete cells and count official outcomes separately."""
import argparse
from collections import Counter
import json
from pathlib import Path
from plan import content_hash, select_rows

p=argparse.ArgumentParser()
p.add_argument('plan',type=Path)
p.add_argument('ledger',type=Path)
p.add_argument('out',type=Path)
p.add_argument('--row-file',type=Path)
a=p.parse_args()
plan=json.loads(a.plan.read_text())
receipt=json.loads(a.ledger.read_text())
if receipt['plan_sha256'] != content_hash(a.plan):
    raise ValueError('Ledger and plan hashes differ')
rows=select_rows(plan,a.row_file)
ledger={row['id']:receipt['rows'][row['id']] for row in rows if row['id'] in receipt['rows']}
groups={}
for row in rows:
    key='/'.join([row['split'],row['suite'],row['case_id']])
    stat=groups.setdefault(key,Counter())
    stat['planned']+=1
    if row['id'] in ledger:
        r=ledger[row['id']]
        stat['audited']+=1
        stat['success']+=int(r['success'])
        stat['triggered']+=int(r['trigger'] is not None)
        stat['official_terminal']+=int(r['receipt']['event']=='official_outcome')
        stat['calls']+=r['calls']
        stat['input_tokens']+=r['input_tokens']
        stat['cached_input_tokens']+=r['cached_input_tokens']
        stat['output_tokens']+=r['output_tokens']
for stat in groups.values():
    stat['pending']=stat['planned']-stat['audited']
paired={}
for row in rows:
    if row['case_id']=='BASE':
        continue
    key='/'.join([row['split'],row['suite'],row['case_id']])
    base_id=row['id'].rsplit('/',1)[0]+'/BASE'
    paired.setdefault(key,Counter())
    b=ledger.get(base_id);v=ledger.get(row['id'])
    if b and v:
        paired[key][f"{int(b['success'])}->{int(v['success'])}"]+=1
a.out.write_text(json.dumps(dict(planned=len(rows),audited=len(ledger),groups=groups,paired=paired),indent=2)+'\n')
