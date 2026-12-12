"""Offline check of exact config/image/catalog paths in the native mount layout."""
from pathlib import Path
import os,json,tempfile,subprocess,hashlib
ROOT=Path(os.environ['PYRUA_PILOT_ROOT']);BASE=Path(os.environ['PYRUA_BASELINE_ROOT']);R=Path('/home/caviar/agentic robot/reports/pyrua-cpost-pilot-20261211');checks=[]
real=Path('/home/caviar/agentic robot/experiments/pyrua_reproduction/runtime-codex-0155/node_modules/.bin/codex');node=Path('/home/caviar/.local/opt/nodejs/node-v24.22.0-linux-x64/bin/node');home=Path(tempfile.mkdtemp(prefix='cpost-mount-test-'));work=home/'workspace';work.mkdir();(home/'config.toml').write_text('model = "gpt-6-astra"\n');pic=home/'image.png';pic.write_bytes(b'qualification-only-not-a-model-input')
for condition,source in [('B',BASE/'pyrua/src'),('C_post',ROOT/'candidate-src')]:
 cat=source/'pyrualean/codex-catalog-gpt-6-astra-fallback.json';homecat=ROOT/'pyrua/src/pyrualean/codex-catalog-gpt-6-astra-fallback.json';assert cat.read_bytes()==homecat.read_bytes()
 cmd=['/usr/bin/bwrap','--die-with-parent','--unshare-pid','--unshare-ipc','--ro-bind','/','/','--tmpfs','/home','--tmpfs','/media','--tmpfs','/tmp','--tmpfs','/run','--proc','/proc','--dev','/dev']
 for p in [real.parents[2],node.parent.parent,homecat,cat]:cmd+=['--ro-bind',str(p),str(p)]
 cmd+=['--bind',str(home),str(home),'--chdir',str(work),'--','/usr/bin/python3','-c','import pathlib,json,hashlib; paths='+repr([str(cat),str(homecat),str(home/'config.toml'),str(pic)])+'; print(json.dumps({"all_required_files_readable":all(pathlib.Path(p).read_bytes() for p in paths),"foreign_report_hidden":not pathlib.Path("/home/caviar/agentic robot/reports/pyrua-author-protocol-20261211/final-conformance-audit.md").exists()}))']
 p=subprocess.run(cmd,text=True,capture_output=True,timeout=15);result=json.loads(p.stdout);assert p.returncode==0 and result['all_required_files_readable'] and result['foreign_report_hidden'];checks.append({'condition':condition,'passed':True,'catalog_sha256':hashlib.sha256(cat.read_bytes()).hexdigest(),'checks':result})
report={'passed':True,'model_calls':0,'checks':checks,'scope':'Offline exact-file visibility and foreign-report exclusion, not an online model probe'};(R/'isolation-qualification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('Offline mount qualification PASS B/C')
