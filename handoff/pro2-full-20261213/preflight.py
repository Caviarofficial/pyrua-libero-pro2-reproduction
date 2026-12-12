"""Verify frozen bytes and host prerequisites without launching a model."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
roots = dict(formal=Path(os.environ['PYRUA_FORMAL_ROOT']), repro=Path(os.environ['PYRUA_REPRO_ROOT']),
             workspace=HERE.parents[1], openpi_data=Path(os.environ['OPENPI_DATA_HOME']))
lock=json.loads((HERE/'frozen/1043-path-relative.json').read_text())
missing=[]
for name,h in lock.items():
    scope,relative=name.split('/',1)
    p=roots[scope]/relative
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:
        missing.append(str(p))
if missing:
    raise SystemExit(f'Frozen-byte check failed on {len(missing)} paths. First paths:\n'+'\n'.join(missing[:15]))
assert len(lock)==1043
for key in ('PYRUA_PYTHON','PRO2_PYTHON','PI05_CHECKPOINT_PATH','SAM3_CHECKPOINT_PATH',
            'PORTABLE_CODEX_NODE','PORTABLE_CODEX_ENTRY'):
    if not Path(os.environ[key]).exists():
        raise SystemExit('Missing dependency '+key)
pi05=Path(os.environ['PI05_CHECKPOINT_PATH'])
weights={
    pi05/'model.safetensors':7473091464,
    pi05/'metadata.pt':3236,
    pi05/'physical-intelligence/libero/norm_stats.json':4507,
    Path(os.environ['SAM3_CHECKPOINT_PATH']):3450062241,
}
for checkpoint,expected in weights.items():
    if not checkpoint.is_file() or checkpoint.stat().st_size!=expected:
        raise SystemExit(f'Missing or incomplete pinned checkpoint: {checkpoint}')
for exe in ('bwrap','nvidia-smi'):
    if not shutil.which(exe):
        raise SystemExit('Missing program '+exe)
version=subprocess.check_output([os.environ['CODEX_BIN'],'--version'],text=True).strip()
assert version.split()[-1]=='0.155.1',version
subprocess.run(['bwrap','--unshare-pid','--unshare-ipc','--ro-bind','/','/','/bin/true'],check=True)
import torch
assert torch.cuda.is_available()
from experiments.pyrua_reproduction.pro2_bridge.host import build_robot
from libero_remote import RemoteLiberoEnv
from pyrualean import play
from rpent.robots.components.pi05_vla_server import Pi05VLAFacade
print('Frozen bytes:',len(lock),'|',version,'|',torch.cuda.get_device_name(0),flush=True)
