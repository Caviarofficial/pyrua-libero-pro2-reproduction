"""Exactly eight allocated B/H episodes. No outcome-dependent retries or swaps."""
import os,sys,json,hashlib,subprocess,time,collections
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageChops
HERE=Path(__file__).resolve().parent;W=HERE.parents[2];R=W/'reports/pyrua-efficiency-v2';ROOT=Path(os.environ['PYRUA_PILOT_ROOT']);BASE=Path(os.environ['PYRUA_BASELINE_ROOT'])
sys.path.insert(0,str(HERE.parent/'v2'))
from episode_audit import audit
from accounting import episode,call_cost

def write(p,d):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def gate():
 for root in [BASE,ROOT]:
  d=json.loads((root/'acceptance-report.json').read_text());assert d['passed']
  for p,h in d['source_hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p

def extra_audit(out,condition):
 checks={};prompt=(out/'actual-task-prompt.txt').read_text();checks['native_API_preserved']='checked_move_to' not in prompt and 'checked_move_pose' not in prompt
 wire=[json.loads(l) for l in (out/'requests.jsonl').read_text().splitlines()];comp={r['response_id']:r for r in wire if r['event']=='response_completed'};trace={}
 for p in (out/'rollout-evidence').rglob('*.jsonl'):
  for l in p.open():
   e=json.loads(l)
   if e.get('type')=='token_usage_record':trace[e['payload']['response_id']]=e['payload']['usage']
 checks['usage_ids_match']=set(comp)==set(trace);fields=['input_tokens','cached_input_tokens','cache_write_tokens','output_tokens','reasoning_output_tokens'];mismatches=[]
 for k,c in comp.items():
  a=call_cost(c['usage']);b=trace.get(k,{})
  for f in fields:
   v=b.get('cache_write_input_tokens',0) if f=='cache_write_tokens' else b.get(f)
   if a.get(f)!=v:mismatches.append([k,f,a.get(f),v])
 checks['usage_all_values_match']=not mismatches
 cap=cv2.VideoCapture(str(out/'episode/episode.mp4'));frames=0;expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
 while True:
  ok,im=cap.read()
  if not ok:break
  frames+=1
 cap.release();checks['video_fully_decodes']=frames>0 and frames==expected
 calls=[json.loads(l) for l in (out/'episode/calls.jsonl').read_text().splitlines()];journal=[json.loads(l) for l in (out/'postcondition-events.jsonl').read_text().splitlines()] if (out/'postcondition-events.jsonl').exists() else []
 checks['B_no_postcondition_intervention']=condition!='B' or not journal
 checks['source_import_condition']=('candidate-src' in json.loads((out/'pilot-condition.json').read_text())['module_file'])==(condition=='H')
 report={'passed':all(checks.values()),'checks':checks,'mismatches':mismatches,'frames':frames,'actual_env_steps':sum(c.get('env_steps') or 0 for c in calls),'stateful_calls':sum(bool(c.get('stateful')) for c in calls),'VLA_invocations':sum(c['tool'] in ['pi0_pick','pi0_doubled'] for c in calls),'images_requested':sum(c['tool']=='artifact' for c in calls),'postcondition_invocations':sum(c['event']=='invoked' for c in journal),'postcondition_interruptions':sum(c['event']=='interrupted' for c in journal),'postcondition_journal':journal}
 write(out/'pilot-audit.json',report);return report

def pair_audit(a,b,out):
 checks={};checks['xml']=(a/'state-audit/scene.xml').read_bytes()==(b/'state-audit/scene.xml').read_bytes();x=np.load(a/'state-audit/settled-state.npy');y=np.load(b/'state-audit/settled-state.npy');checks['full_state']=np.array_equal(x,y)
 for cam in ['agentview_high.png','wrist_high.png']:
  pa=sorted((a/'episode'/cam).glob('*.png'))[0];pb=sorted((b/'episode'/cam).glob('*.png'))[0]
  with Image.open(pa) as l,Image.open(pb) as r:checks[cam]=l.size==r.size and ImageChops.difference(l.convert('RGB'),r.convert('RGB')).getbbox() is None
 report={'passed':all(checks.values()),'checks':checks};write(out,report);return report

def summary():
 attempts=[]
 for p in sorted((ROOT/'runs').glob('*.attempt.json')):
  d=json.loads(p.read_text());out=Path(d['output'])
  if (out/'transport-report.json').exists():d.update(episode(out))
  if (out/'pilot-audit.json').exists():d['diagnostic']=json.loads((out/'pilot-audit.json').read_text())
  attempts.append(d)
 selected=[x for x in attempts if x.get('selected_primary')];totals={}
 for arm in ['B','H']:
  rs=[x for x in selected if x['condition']==arm];totals[arm]={'episodes':len(rs),'successes':sum(bool(x['physical_success']) for x in rs),'model_calls':sum(x['model_request_attempts'] for x in rs),'paper_usd':sum(x['estimated_paper_usd'] for x in rs),'env_steps':sum(x['diagnostic']['actual_env_steps'] for x in rs),'wall_s_including_startup':sum(x['finished_unix']-x['started_unix'] for x in rs),'guard_invocations':sum(x['diagnostic']['postcondition_invocations'] for x in rs),'guard_interruptions':sum(x['diagnostic']['postcondition_interruptions'] for x in rs),'tokens':{k:sum(x['tokens'][k] for x in rs) for k in ['input_tokens','cached_input_tokens','output_tokens','reasoning_output_tokens']}}
 blocks=collections.defaultdict(dict)
 for x in selected:blocks[x['block']][x['condition']]=x
 outcomes=collections.Counter()
 for x in blocks.values():
  if set(x)=={'B','H'}:outcomes[('B+' if x['B']['physical_success'] else 'B-')+('C+' if x['H']['physical_success'] else 'C-')]+=1
 report={'planned_valid_episodes':8,'completed_valid_episodes':len(selected),'attempts':attempts,'per_arm':totals,'paired_outcomes':dict(outcomes),'scope':'Current concurrent 4-instance exploratory pilot only; no mixing formal-v2 baseline','unknown_usage_attempts':sum(not x.get('usage_complete',False) for x in attempts),'all_known_attempt_costs_paper_usd':sum(x.get('known_receipts_paper_usd',0) for x in attempts),'not_actual_bill':True};write(ROOT/'pilot-summary.json',report);write(R/'pilot-summary.json',report);return report

def main():
 gate();rows=json.loads((ROOT/'allocation.json').read_text())['rows'];target=ROOT/'runs';target.mkdir(exist_ok=True);selected=[]
 for row in rows:
  name=f"{row['index']:02}-{row['condition']}-{row['suite']}-t{row['task']}-s{row['seed']}";prev=[json.loads(p.read_text()) for p in sorted(target.glob(name+'-attempt*.attempt.json'))];valid=[x for x in prev if x.get('selected_primary')]
  assert len(valid)<=1
  if valid:selected.append(valid[0]);continue
  for attempt in range(len(prev)+1,4):
   gate();out=target/(name+f'-attempt{attempt}');assert not out.exists();record={**row,'attempt':attempt,'output':str(out),'started_unix':time.time(),'selected_primary':False};path=target/(out.name+'.attempt.json');write(path,record);write(ROOT/'batch-status.json',{'status':'running','completed':len(selected),'total':8,'current':record,'pid':os.getpid()})
   cmd=[os.environ['PYRUA_PYTHON'],str(HERE/'runtime.py'),'--condition',row['condition'],'--suite',row['suite'],'--task',str(row['task']),'--seed',str(row['seed']),'--out',str(out)]
   with (target/(out.name+'.dispatcher.log')).open('wb') as log:run=subprocess.run(cmd,env=os.environ.copy(),cwd=W,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   record.update(returncode=run.returncode,finished_unix=time.time())
   if run.returncode==0:
    basic=audit(out,'B');extra=extra_audit(out,row['condition']);record.update(audit_passed=basic['passed'] and extra['passed'],physical_success=basic['physical_success'])
    if not record['audit_passed']:write(path,record);summary();raise RuntimeError('Protocol audit failed; do not retry semantically invalid attempt')
    record['selected_primary']=True;write(path,record);selected.append(record);summary();break
   record.update(technical_error=True);write(path,record);summary()
   if attempt==3:raise RuntimeError('Technical retry allotment exhausted')
   time.sleep(3)
  if row['order_in_block']==1:
   pa=pair_audit(Path(selected[-2]['output']),Path(selected[-1]['output']),target/f"block-{row['block']}-pair-audit.json");assert pa['passed'],'Initial state mismatch'
   last={x['condition']:x for x in selected[-2:]}
   if last['B']['physical_success'] and not last['H']['physical_success']:
    write(ROOT/'batch-status.json',{'status':'stopped_paired_success_loss','completed':len(selected),'total':8});return
 report=summary();assert report['completed_valid_episodes']==8;gate();write(ROOT/'batch-status.json',{'status':'complete','completed':8,'total':8,'finished_unix':time.time()});print('PILOT COMPLETE 8/8',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  write(ROOT/'batch-status.json',{'status':'stopped_for_review','exception_type':type(e).__name__,'message':str(e),'finished_unix':time.time()});raise
