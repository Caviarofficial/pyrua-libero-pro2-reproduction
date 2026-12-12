"""Paper-price estimates from complete receipts; never an account billing claim."""
from collections import defaultdict
from pathlib import Path
import json
PRICES={'input':10.0,'cached_input':1.0,'cache_write':12.5,'output_including_reasoning':50.0,'unit_tokens':1000000,'as_of':'2026-09','source':'https://arxiv.org/html/2610.01939v2#A5'}
def call_cost(usage):
 if not isinstance(usage,dict) or any(type(usage.get(k)) is not int for k in ['input_tokens','output_tokens']):return {'complete':False,'reason':'missing input/output usage'}
 inp,out=usage['input_tokens'],usage['output_tokens'];detail=usage.get('input_tokens_details') or {};out_detail=usage.get('output_tokens_details') or {}
 cached=detail.get('cached_tokens',usage.get('cached_input_tokens',0));write_fields=[(detail,'cache_creation_tokens'),(detail,'cache_write_tokens'),(usage,'cache_creation_input_tokens'),(usage,'cache_write_input_tokens')]
 writes=next((d[k] for d,k in write_fields if k in d),0);write_reported=any(k in d for d,k in write_fields)
 if any(type(x) is not int or x<0 for x in [inp,out,cached,writes]) or cached+writes>inp:raise ValueError('Invalid cache/token allocation')
 # Input is total including cached and any explicitly reported cache writes.
 # Reasoning is already included in output_tokens; never add it again.
 ordinary=inp-cached-writes;long=inp>272000
 cost=((ordinary*10+cached*1+writes*12.5)*(2 if long else 1)+out*50*(1.5 if long else 1))/1e6
 return {'complete':True,'input_tokens':inp,'ordinary_input_tokens':ordinary,'cached_input_tokens':cached,'cache_write_tokens':writes,'cache_write_tokens_reported':write_reported,'cache_write_scope':'explicit receipt if present; otherwise zero reported separate cache-write tokens, not proof of provider-internal cache behavior','output_tokens':out,'reasoning_output_tokens':out_detail.get('reasoning_tokens',usage.get('reasoning_output_tokens',0)),'long_context_surcharge':long,'estimated_paper_usd':cost}
def episode(folder):
 folder=Path(folder);rows=[json.loads(l) for l in (folder/'requests.jsonl').read_text().splitlines()] if (folder/'requests.jsonl').exists() else []
 admitted=[r for r in rows if r['event']=='request_admitted'];receipts=[r for r in rows if r['event']=='response_completed'];byid={}
 for receipt in receipts:
  key=receipt.get('response_id')
  if not key or key in byid:raise ValueError('Missing or duplicate response identity')
  byid[key]=receipt
 costs=[call_cost(r.get('usage')) for r in receipts];complete=len(receipts)==len(admitted) and all(c['complete'] for c in costs)
 statepath=folder/'episode/states.json';state=json.loads(statepath.read_text())['steps'] if statepath.exists() else []
 native=bool(state[-1]['terminated']) if state else None
 transport=json.loads((folder/'transport-report.json').read_text()) if (folder/'transport-report.json').exists() else {}
 protocol=transport.get('transport_passed',False) and bool(state) and not transport.get('component_errors')
 return {'physical_success':native,'protocol_valid':bool(protocol),'usage_complete':complete,'model_request_attempts':len(admitted),'complete_usage_receipts':len(receipts),'estimated_paper_usd':sum(c['estimated_paper_usd'] for c in costs if c['complete']) if complete else None,'known_receipts_paper_usd':sum(c['estimated_paper_usd'] for c in costs if c['complete']),'tokens':{k:sum(c.get(k,0) for c in costs) for k in ['input_tokens','cached_input_tokens','cache_write_tokens','output_tokens','reasoning_output_tokens']},'call_costs':costs,'not_measured_account_bill':True}
def summarize(root):
 root=Path(root);attempts=[]
 for path in sorted((root/'development').glob('*.attempt.json')):
  r=json.loads(path.read_text());folder=Path(r['output'])
  if (folder/'transport-report.json').exists():r.update(episode(folder))
  else:r.update(protocol_valid=False,usage_complete=False,physical_success=None)
  attempts.append(r)
 selected=[r for r in attempts if r.get('selected_primary') and r.get('protocol_valid') and r.get('usage_complete')]
 pairs=defaultdict(dict)
 for r in selected:
  key=(r['suite'],r['task'],r['seed'])
  if r['arm'] in pairs[key]:raise ValueError('Two selected attempts for one allocated arm')
  pairs[key][r['arm']]=r
 complete=[p for p in pairs.values() if set(p)=={'A','B'}];joint=[p for p in complete if all(p[a]['physical_success'] for a in ['A','B'])]
 def totals(rows):
  arms={a:{'episodes':sum(r['arm']==a for r in rows),'successes':sum(r['physical_success'] for r in rows if r['arm']==a),'model_request_attempts':sum(r['model_request_attempts'] for r in rows if r['arm']==a),'estimated_paper_usd':sum(r['estimated_paper_usd'] for r in rows if r['arm']==a),**{k:sum(r['tokens'][k] for r in rows if r['arm']==a) for k in ['input_tokens','cached_input_tokens','cache_write_tokens','output_tokens','reasoning_output_tokens']}} for a in ['A','B']}
  ratio={k:(arms['A'][k]/arms['B'][k] if arms['B'][k] else None) for k in ['model_request_attempts','estimated_paper_usd','input_tokens','output_tokens']}
  return {'per_arm':arms,'A_over_B_total_ratios':ratio}
 report={'scope':'formal-v2 only; acceptance and v1 excluded','planned_episodes':48,'selected_valid_episodes':len(selected),'attempts_observed':len(attempts),'technical_attempts':sum(not r['protocol_valid'] or not r['usage_complete'] for r in attempts),'complete_pairs':len(complete),'joint_success_pairs':len(joint),'all_valid_episodes':totals(selected),'complete_paired_set':totals([r for p in complete for r in p.values()]),'jointly_solved_set':totals([r for p in joint for r in p.values()]),'all_attempt_known_receipts_paper_usd':sum(r.get('known_receipts_paper_usd',0) for r in attempts),'unknown_usage_attempts':sum(not r.get('usage_complete',False) for r in attempts),'prices':PRICES,'billing_scope':'Paper-equivalent estimate from observable token receipts; subscription cost/API actual bill not measured; absent cache-write counters are explicitly identified in each call.','attempts':attempts}
 (root/'formal-summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');return report
