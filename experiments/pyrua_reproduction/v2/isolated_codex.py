#!/usr/bin/python3
"""Mount isolation for the agent only; MCP robot services remain outside it."""
import json,os,sys
from pathlib import Path
REAL=Path('/home/caviar/agentic robot/experiments/pyrua_reproduction/runtime-codex-0155/node_modules/.bin/codex')
NODE=Path('/home/caviar/.local/opt/nodejs/node-v24.22.0-linux-x64/bin/node')
if sys.argv[1:] in [['--version'],['-V']]:os.execv(str(NODE),[str(NODE),str(REAL),*sys.argv[1:]])
home=Path(os.environ['CODEX_HOME']);spec=json.loads((home/'isolation.json').read_text())
args=sys.argv[1:]
# Native B passes initial image files and a last-message output outside cwd.
# Expose those individual files, never the surrounding episode or study tree.
for i, arg in enumerate(args[:-1]):
 if arg in {'-i','--image'}:
  spec['read_only'].extend(str(Path(v).resolve()) for v in args[i+1].split(','))
 if arg in {'-o','--output-last-message'}:
  path=Path(args[i+1]).resolve();path.parent.mkdir(parents=True,exist_ok=True);path.touch(exist_ok=True);spec['writable'].append(str(path))
cmd=['/usr/bin/bwrap','--die-with-parent','--unshare-pid','--unshare-ipc','--ro-bind','/','/','--tmpfs','/home','--tmpfs','/media','--tmpfs','/tmp','--tmpfs','/run','--proc','/proc','--dev','/dev']
for folder in [str(REAL.parents[2]),str(NODE.parent.parent),*spec['read_only']]:cmd+=['--ro-bind',folder,folder]
for folder in [str(home),*spec['writable']]:cmd+=['--bind',folder,folder]
cmd+=['--chdir',spec['cwd'],'--',str(NODE),str(REAL),*sys.argv[1:]]
if args == ['--isolation-check']:
 cmd=cmd[:cmd.index('--')]+['--','/usr/bin/python3','-c', 'import os,json,pathlib; w=pathlib.Path.cwd(); (w/"isolation-write-test").write_text("ok"); print(json.dumps({"own_workspace_writable":True,"study_report_visible":os.path.exists("/home/caviar/agentic robot/reports/pyrua-author-protocol-20261211/final-conformance-audit.md"),"old_cohort_visible":os.path.exists("/media/caviar/CB11C1184414F5E2/agentic robot/pyrua-reproduction-20261211/formal-v1/batch-progress.json"),"real_codex_home_visible":os.path.exists("/home/caviar/.codex/auth.json")}))']
os.execv(cmd[0],cmd)
