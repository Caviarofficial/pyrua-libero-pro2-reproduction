"""Fill missing declared distributions without upgrading the pinned runtime."""
import os,subprocess,json,re
from pathlib import Path
root=Path(os.environ['PYRUA_FORMAL_ROOT']);python=os.environ['PYRUA_PYTHON'];history=[]
for i in range(6):
 run=subprocess.run([python,'-m','pip','check'],capture_output=True,text=True);history.append({'iteration':i,'returncode':run.returncode,'output':run.stdout+run.stderr});(root/'audit/dependency-completion.json').write_text(json.dumps(history,indent=2)+'\n')
 if run.returncode==0:print('All declared package requirements satisfied',flush=True);break
 missing=sorted(set(re.findall(r'requires ([a-zA-Z0-9_-]+), which is not installed',run.stdout)))
 if not missing:raise SystemExit('Version conflicts require review; no implicit upgrades')
 specs=[{'openai-codex-cli-bin':'openai-codex-cli-bin==0.137.0a4','claude-agent-sdk':'claude-agent-sdk>=0.1.60'}.get(name,name) for name in missing]
 print({'install_missing':specs},flush=True)
 subprocess.run(['uv','pip','install','--python',python,'--no-deps',*specs],check=True)
else:raise SystemExit('Dependency completion exceeded review limit')
