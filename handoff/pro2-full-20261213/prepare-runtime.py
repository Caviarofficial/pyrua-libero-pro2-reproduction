"""Relocate copied Python interpreter links and write local launch configuration."""
import argparse
import json
import os
from pathlib import Path
import shlex


def write_relocated(path, content):
    temporary=path.with_suffix(path.suffix+'.relocated')
    temporary.write_text(content)
    temporary.replace(path)


def main():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser()
    p.add_argument('runtime',type=Path)
    p.add_argument('--config',type=Path,default=here/'config.local.sh')
    a=p.parse_args()
    if a.config.exists():
        raise SystemExit(f'Configuration already exists: {a.config}')
    root=a.runtime.resolve()
    assert (root/'.complete').is_file(), 'Runtime copy is incomplete'
    original=json.loads((root/'origin-prefixes.json').read_text())
    base=root/'repro/envs/probe-ubuntu22-py311'
    simulator=root/'official/env'
    # Only rewrites computed interpreter links and venv dependency lookup, outside the frozen source lock.
    for current,old in ((base,original['py311']),(simulator,original['simulator'])):
        for item in current.rglob('*'):
            if item.is_symlink():
                candidate=str(item.readlink())
                for prefix in (old, str(current)):
                    if candidate.startswith(prefix+'/'):
                        destination=current/candidate[len(prefix)+1:]
                        item.unlink()
                        item.symlink_to(os.path.relpath(destination,item.parent))
                        break
    venv=root/'formal-v2/venv'
    link=venv/'bin/python'
    assert link.is_symlink()
    link.unlink()
    link.symlink_to(os.path.relpath(base/'bin/python',link.parent))
    metadata=venv/'pyvenv.cfg'
    lines=metadata.read_text().splitlines()
    write_relocated(metadata, '\n'.join(f'home = {base}/bin' if line.startswith('home = ') else line
                                  for line in lines)+'\n')
    pth=venv/'lib/python3.11/site-packages/shared-pinned-dependencies.pth'
    write_relocated(pth, str(base/'lib/python3.11/site-packages')+'\n')
    block=(here/'config.example.sh').read_text().replace('RUNTIME_ROOT=/mnt/pyrua-pro2-runtime',
                                                        'RUNTIME_ROOT='+shlex.quote(str(root)))
    a.config.write_text(block)
    print('Wrote',a.config)


if __name__=='__main__':
    main()
