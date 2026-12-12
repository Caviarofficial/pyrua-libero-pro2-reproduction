"""Freeze exact allocation and implementation only after P0 and qualification."""
import json,hashlib,os
from pathlib import Path
W=Path('/home/caviar/agentic robot');R=W/'reports/pyrua-cpost-pilot-20261211';ROOT=Path(os.environ['PYRUA_PILOT_ROOT']);BASE=Path(os.environ['PYRUA_BASELINE_ROOT'])
def main():
 p0=json.loads((R/'P0-gate.json').read_text());q=json.loads((R/'qualification.json').read_text());assert p0['passed'] and q['passed'] and q['physics_executed']
 alloc=json.loads((W/'reports/pyrua-research-refresh-20261211/proposed-bc-pilot.json').read_text());rows=[]
 for block,x in enumerate(alloc['rows']):
  for order,arm in enumerate(x['arm_order']):rows.append({'index':len(rows),'block':block,'order_in_block':order,'condition':arm,'suite':x['suite'],'task':x['task'],'seed':x['seed'],'stratum':x['stratum']})
 assert len(rows)==8
 # Existing allocation/history files are inspected separately and recorded; these
 # are same tasks/new formal-v2 seeds, not claimed as globally unseen tasks.
 evidence={'formal_v2_overlap':False,'tasks_previously_seen':True,'prior_history_scope':'Workspace experiment allocations and run manifests inspected; no assertion of global unseen tasks/seeds. These instances did not tune the current candidate.','rule':'Never replace based on online outcomes.'}
 history=[]
 for path in (W/'experiments/pyrua_reproduction').glob('*allocation*.json'):
  try:obj=json.loads(path.read_text())
  except Exception:continue
  history.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'contains_seed3or4_text':'"seed": 3' in path.read_text() or '"seed": 4' in path.read_text()})
 evidence['allocation_files']=history
 (R/'history-overlap-audit.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
 plan={'stage':'8-episode exploratory B/C_post pilot','rows':rows,'decision_rules':alloc['decision_rules'],'rules':{'real_model_requests':40,'wall_clock_s':7200,'env_steps':10000,'technical_attempts_per_arm':3,'selection':'first protocol/usage complete; physical success irrelevant','normal_failure_retry':False,'C_changes':'optional checked approach methods and their API documentation only','B_source':'frozen formal-v2 source and native runtime','first_visible_result_has_no_selection_influence':True}}
 (ROOT/'allocation.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
 sources={}
 for folder in [ROOT/'candidate-src/pyrualean',W/'experiments/pyrua_reproduction/c_post']:
  for path in folder.rglob('*'):
   if path.is_file() and '__pycache__' not in str(path) and path.suffix in ['.py','.sh','.json']:sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
 for path in [ROOT/'allocation.json',R/'P0-gate.json',R/'qualification.json',R/'history-overlap-audit.json']:sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
 gate={'passed':True,'P0_reviewed':32,'qualification_checks':len(q['checks']),'source_hashes':sources,'baseline_acceptance':str(BASE/'acceptance-report.json'),'qualification_model_calls':0,'release_scope':'exactly allocated 8 valid episodes; retain technical attempts; no outcome-based swaps'}
 (ROOT/'acceptance-report.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2)+'\n');(R/'pilot-acceptance.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2)+'\n');print('PILOT GATE PASS',len(sources),'frozen files')
if __name__=='__main__':main()
