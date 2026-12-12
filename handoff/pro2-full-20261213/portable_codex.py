#!/usr/bin/python3
"""Mount the same per-episode isolation using configured host paths."""
import json
import os
from pathlib import Path
import sys

node = Path(os.environ['PORTABLE_CODEX_NODE']).resolve()
entry = Path(os.environ['PORTABLE_CODEX_ENTRY']).resolve()
cli_root = Path(os.environ['PORTABLE_CODEX_PACKAGE']).resolve()
args = sys.argv[1:]
if args in (['--version'], ['-V']):
    os.execv(str(node), [str(node),str(entry),*args])
home = Path(os.environ['CODEX_HOME'])
spec = json.loads((home/'isolation.json').read_text())
for i,arg in enumerate(args[:-1]):
    if arg in {'-i','--image'}:
        spec['read_only'].extend(str(Path(v).resolve()) for v in args[i+1].split(','))
    if arg in {'-o','--output-last-message'}:
        p = Path(args[i+1]).resolve()
        p.parent.mkdir(parents=True,exist_ok=True)
        p.touch(exist_ok=True)
        spec['writable'].append(str(p))
cmd=['/usr/bin/bwrap','--die-with-parent','--unshare-pid','--unshare-ipc','--ro-bind','/','/',
     '--proc','/proc','--dev','/dev']
for folder in ('/home','/media','/mnt','/tmp','/run','/opt','/workspace','/srv'):
    if Path(folder).is_dir():
        cmd += ['--tmpfs',folder]
for p in (cli_root,node.parent,*map(Path,spec['read_only'])):
    cmd+=['--ro-bind',str(p),str(p)]
for p in (home,*map(Path,spec['writable'])):
    cmd+=['--bind',str(p),str(p)]
cmd+=['--chdir',spec['cwd'],'--',str(node),str(entry),*args]
os.execv(cmd[0],cmd)
