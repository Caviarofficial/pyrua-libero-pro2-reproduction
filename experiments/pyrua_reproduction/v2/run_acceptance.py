"""Run one real A/B qualification pair, then freeze and release the fixed cohort."""
import json,hashlib,os,subprocess,time
from pathlib import Path
from episode_audit import audit
from batch import pair_audit
HERE=Path(__file__).resolve().parent;ROOT=Path(os.environ['PYRUA_FORMAL_ROOT'])
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def main():
 pre=json.loads((ROOT/'preflight-report.json').read_text());assert pre['passed']
 inventory=json.loads((ROOT/'audit/runtime-inventory.json').read_text());hashes=inventory['source_hashes'];row=json.loads((ROOT/'allocation.json').read_text())['acceptance'];selected={};checks=[]
 def check(name,passed,detail=None):checks.append({'name':name,'passed':bool(passed),'detail':detail})
 write(ROOT/'implementation-status.json',{'status':'real_pair_acceptance_running','preflight_passed':True,'cohort_started':False,'started_unix':time.time()})
 for arm in ['A','B']:
  for attempt in range(1,4):
   out=ROOT/'acceptance'/f'real-{arm}-attempt{attempt}'
   if out.exists():
    receipt=out/'transport-report.json'
    previous=json.loads(receipt.read_text()) if receipt.exists() else {}
    if previous.get('reviewed_technical') and not previous.get('transport_passed'):
     continue
    raise RuntimeError('Existing acceptance attempt must be reviewed: '+str(out))
   command=[os.environ['PYRUA_PYTHON'],str(HERE/'runtime.py'),arm,'--suite',row['suite'],'--task',str(row['task']),'--seed',str(row['seed']),'--out',str(out)]
   with (ROOT/'acceptance'/f'real-{arm}-attempt{attempt}.log').open('wb') as log:run=subprocess.run(command,cwd=HERE,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
   if run.returncode!=0:
    if attempt<3:continue
    check(arm+' complete technical transport',False,str(out));break
   result=audit(out,arm);check(arm+' complete protocol audit',result['passed'],str(out/'episode-audit.json'));selected[arm]=out;break
 if set(selected)=={'A','B'}:
  pair=pair_audit(selected['A'],selected['B'],ROOT/'acceptance/real-pair-initial-state.json');check('A/B same initialized scene',pair['passed'])
 for filename,digest in hashes.items():
  if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=digest:check('unchanged configuration during real pair',False,filename)
 check('all preflight checks passed',pre['passed'],str(ROOT/'preflight-report.json'))
 check('two accepted arms',set(selected)=={'A','B'})
 report={'passed':all(c['passed'] for c in checks),'checks':checks,'preflight':pre,'source_hashes':hashes,'accepted_outputs':{a:str(p) for a,p in selected.items()},'frozen_unix':time.time(),'scope':'Small local LIBERO-PRO reproduction; historical author artifacts unavailable and hardware/scale differences explicit'}
 write(ROOT/'acceptance-report.json',report);write(ROOT/'implementation-status.json',{'status':'accepted_ready_for_batch' if report['passed'] else 'acceptance_failed','preflight_passed':True,'real_pair_passed':report['passed'],'cohort_started':False,'failed_checks':[c for c in checks if not c['passed']]});print(json.dumps({'passed':report['passed'],'checks':checks},ensure_ascii=False),flush=True)
 if not report['passed']:raise SystemExit(1)
if __name__=='__main__':main()
