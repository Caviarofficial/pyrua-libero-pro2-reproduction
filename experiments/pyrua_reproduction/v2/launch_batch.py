"""Start the accepted cohort under a durable owner; never launch duplicates."""
import os,json,subprocess,time
from pathlib import Path
from batch import verify_gate
root=Path(os.environ['PYRUA_FORMAL_ROOT']);here=Path(__file__).resolve().parent
verify_gate()
if (root/'batch-owner.json').exists() or (root/'batch-status.json').exists():raise RuntimeError('Batch owner exists; inspect before restart')
with (root/'batch.log').open('wb') as log:
 p=subprocess.Popen([os.environ['PYRUA_PYTHON'],str(here/'batch.py')],cwd=here,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
owner={'pid':p.pid,'started_unix':time.time(),'ownership':'Detached process session, no chat/PTY dependency','cohort':'48 episodes, original order','acceptance':str(root/'acceptance-report.json')};(root/'batch-owner.json').write_text(json.dumps(owner,indent=2)+'\n');print(json.dumps(owner),flush=True)
