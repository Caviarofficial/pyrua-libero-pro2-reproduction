"""Fixed serial cohort with preregistered outcome-independent technical retries."""
import hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageChops
from accounting import summarize
from episode_audit import audit
HERE=Path(__file__).resolve().parent;ROOT=Path(os.environ['PYRUA_FORMAL_ROOT'])
def write(path,obj):
 temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)
def verify_gate():
 gate=json.loads((ROOT/'acceptance-report.json').read_text())
 if gate.get('passed') is not True:raise RuntimeError('Real A/B acceptance has not passed')
 for filename,digest in gate['source_hashes'].items():
  if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen configuration changed: '+filename)
def pair_audit(left,right,out):
 a=Path(left);b=Path(right);checks={}
 checks['scene_xml_identical']=(a/'state-audit/scene.xml').read_bytes()==(b/'state-audit/scene.xml').read_bytes()
 x=np.load(a/'state-audit/settled-state.npy');y=np.load(b/'state-audit/settled-state.npy');checks['settled_state_close']=x.shape==y.shape and bool(np.allclose(x,y,rtol=0,atol=1e-10))
 for camera in ['agentview_high.png','wrist_high.png']:
  paths=[sorted((folder/'episode'/camera).glob('*.png'))[0] for folder in [a,b]]
  with Image.open(paths[0]) as l,Image.open(paths[1]) as r:checks[camera]=l.size==r.size and ImageChops.difference(l.convert('RGB'),r.convert('RGB')).getbbox() is None
 report={'passed':all(checks.values()),'checks':checks,'physical_success_not_required_for_protocol_acceptance':True};write(out,report);return report

def main():
 verify_gate();target=ROOT/'development';target.mkdir(exist_ok=True);rows=json.loads((ROOT/'allocation.json').read_text())['rows'];assert len(rows)==48;selected=[]
 for index,row in enumerate(rows):
  name=f'{index:02d}-{row["arm"]}-{row["suite"]}-t{row["task"]}-s{row["seed"]}'
  # Resume only a previously selected valid attempt; never overwrite a run.
  previous=[json.loads(p.read_text()) for p in sorted(target.glob(name+'-attempt*.attempt.json'))]
  valid=[r for r in previous if r.get('selected_primary')]
  if len(valid)>1:raise RuntimeError('Multiple selected attempts')
  if valid:selected.append(valid[0]);continue
  for attempt in range(len(previous)+1,4):
   verify_gate();output=target/(name+f'-attempt{attempt}');record_path=target/(output.name+'.attempt.json')
   if output.exists() or record_path.exists():raise RuntimeError('Unreviewed partial output: '+str(output))
   command=[os.environ['PYRUA_PYTHON'],str(HERE/'runtime.py'),row['arm'],'--suite',row['suite'],'--task',str(row['task']),'--seed',str(row['seed']),'--out',str(output)]
   record={'index':index,**row,'attempt':attempt,'output':str(output),'started_unix':time.time(),'selected_primary':False};write(record_path,record);write(ROOT/'batch-status.json',{'status':'running','completed':len(selected),'total':48,'current':record,'pid':os.getpid()})
   with (target/(output.name+'.dispatcher.log')).open('wb') as log:run=subprocess.run(command,cwd=HERE,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
   record.update(returncode=run.returncode,finished_unix=time.time())
   if run.returncode==0:
    result=audit(output,row['arm']);record['audit_passed']=result['passed'];record['physical_success']=result['physical_success']
    if not result['passed']:
     write(record_path,record);write(ROOT/'batch-status.json',{'status':'stopped_for_protocol_review','completed':len(selected),'total':48,'current':record,'failed_checks':[c['name'] for c in result['checks'] if not c['passed']]});raise SystemExit('Semantic audit failed; no automatic replacement')
    record['selected_primary']=True;selected.append(record);write(record_path,record);write(ROOT/'batch-progress.json',selected);summarize(ROOT);break
   else:
    record['technical_error']=True;write(record_path,record);summarize(ROOT)
    if attempt==3:
     write(ROOT/'batch-status.json',{'status':'stopped_for_technical_review','completed':len(selected),'total':48,'current':record});raise SystemExit('Three technical attempts exhausted')
    # A short cooling interval only; no outcome-dependent decision.
    time.sleep(3)
  else:raise RuntimeError('No valid attempt and retry allotment exhausted')
  if index%2==1:
   report=pair_audit(selected[-2]['output'],selected[-1]['output'],target/(name+'.pair-audit.json'))
   if not report['passed']:
    write(ROOT/'batch-status.json',{'status':'stopped_for_initial_state_review','completed':len(selected),'total':48,'pair':report});raise SystemExit('A/B initial state mismatch')
  write(ROOT/'batch-status.json',{'status':'running','completed':len(selected),'total':48,'current_index':index,'pid':os.getpid()})
 report=summarize(ROOT);assert report['selected_valid_episodes']==48 and report['complete_pairs']==24
 write(ROOT/'batch-status.json',{'status':'complete','completed':48,'total':48,'finished_unix':time.time(),'technical_attempts':report['technical_attempts']})
 print(json.dumps({'status':'complete','selected_valid_episodes':48,'complete_pairs':24}),flush=True)
if __name__=='__main__':main()
