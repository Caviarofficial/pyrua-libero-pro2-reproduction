"""Mechanical preflight gate; a real A/B pair is a separate mandatory gate."""
import hashlib,json,os,re,subprocess
from pathlib import Path
root=Path(os.environ['PYRUA_FORMAL_ROOT']);accept=root/'acceptance';checks=[]
def load(p):return json.loads(p.read_text())
def check(name,passed,detail=None):checks.append({'name':name,'passed':bool(passed),'detail':detail})
for name in ['vla-dependency-comparison.json','vla-final-lock-comparison.json','sam3-final-lock.json','scene-qualification.json','prompt-schema-review.json','shell-isolation.json','final-focused-tests.json']:
 p=accept/name;check(name,p.exists() and load(p)['passed'],str(p))
base=accept/'request-boundary-local-home';boundary=[load(base/name/'report.json') for name in ['cli-limit-1','cli-limit-2','cli-limit-40','sdk-final-1','sdk-final-2','sdk-final-40']]
check('CLI/SDK request boundaries',len(boundary)==6 and all(r['passed'] for r in boundary),boundary)
for runtime in ['cli','sdk']:
 p=accept/f'last-response-two-tools-{runtime}/report.json';r=load(p);check('last admitted response two tools '+runtime,r['passed'] and r['executed_ticks']==2,str(p))
probe=load(accept/'live-config-probe/transport-report.json');check('live official endpoint probe',probe['transport_passed'] and probe['completed_receipts']==1)
# Reuse a real 300-second measurement only if both binary and MCP server source match.
old=root.parent/'pyrua/src/pyrualean/mcp_server.py';new=root/'pyrua/src/pyrualean/mcp_server.py';timeout=load(Path('/home/caviar/agentic robot/reports/pyrua-author-protocol-20261211/mcp-default-timeout-proof/report.json'))
check('300s timeout and uncancelled queued cell behavior',old.read_bytes()==new.read_bytes() and timeout['cli_version']=='codex-cli 0.155.1' and timeout['matches_paper_300s_timeout'] and timeout['second_tool_queued_until_first_completes'],'Same pinned binary and byte-identical ArmMcpServer source; previous real-duration offline measurement reused')
pip=subprocess.run([os.environ['PYRUA_PYTHON'],'-m','pip','check'],capture_output=True,text=True);(root/'audit/final-pip-check.txt').write_text(pip.stdout+pip.stderr);check('declared dependency consistency',pip.returncode==0,str(root/'audit/final-pip-check.txt'))
for field,expected in [('torch','2.7.1+cu128'),('torchvision','0.22.1+cu128')]:
 m=__import__(field);check(field+' cu128',m.__version__==expected,m.__version__)
check('first public PyRUA clean',subprocess.check_output(['git','-C',str(root/'pyrua'),'status','--porcelain'],text=True).strip()=='')
report={'passed':all(c['passed'] for c in checks),'checks':checks,'real_pair_passed':False,'batch_may_start':False};(root/'preflight-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'passed':report['passed'],'failed':[c['name'] for c in checks if not c['passed']]},ensure_ascii=False))
if not report['passed']:raise SystemExit(1)
