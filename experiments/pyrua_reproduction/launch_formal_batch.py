"""Launch the accepted serial cohort in its own process session."""
import json
import os
import subprocess
import time
from pathlib import Path
from run_formal_batch import verify_gate
from rpent.utils.rpc.http_rpc import HttpRpcClient

root = Path(os.environ['PYRUA_FORMAL_ROOT'])
here = Path(__file__).resolve().parent
verify_gate()
for name in ['vla-rng-durable/qualification.json', 'sam3-cpu-qualification-durable.json']:
    result = json.loads((root / 'acceptance' / name).read_text())
    if not result.get('passed', result.get('same_seed_equal_at_1e_6', False)):
        raise RuntimeError('Durable service qualification failed: ' + name)
import numpy as np
old_sam = json.loads((root / 'acceptance/sam3-cpu-qualification.json').read_text())
new_sam = json.loads((root / 'acceptance/sam3-cpu-qualification-durable.json').read_text())
sam_equal = [r['mask_sha256'] for r in old_sam['requests']] == [r['mask_sha256'] for r in new_sam['requests']]
with np.load(root / 'acceptance/vla-rng/actions.npz') as old_vla, np.load(root / 'acceptance/vla-rng-durable/actions.npz') as new_vla:
    vla_delta = float(np.max(np.abs(old_vla['first'] - new_vla['first'])))
    vla_equal = bool(np.allclose(old_vla['first'], new_vla['first'], rtol=0, atol=1e-6))
assert sam_equal and vla_equal, 'Model output changed after durable handoff'
(root / 'acceptance/durable-handoff-qualification.json').write_text(json.dumps({'passed': True, 'sam3_masks_identical': sam_equal, 'vla_max_abs_delta': vla_delta, 'vla_equal_at_1e_6': vla_equal}, indent=2) + '\n')
for port in [19785, 19786]:
    assert HttpRpcClient(f'http://127.0.0.1:{port}').call('healthz', timeout_s=5)['status'] == 'ok'
if (root / 'batch-owner.json').exists() or (root / 'batch-status.json').exists():
    raise RuntimeError('A batch owner already exists; inspect rather than launch twice')
with (root / 'batch.log').open('wb') as log:
    command = [os.environ['PYRUA_PYTHON'], str(here / 'run_formal_batch.py')]
    process = subprocess.Popen(command, cwd=here, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
owner = {'pid': process.pid, 'command': command, 'started_unix': time.time(), 'ownership': 'Detached process session, stdin=/dev/null; no chat or PTY dependency', 'cohort': '8 tasks x 3 seeds x A/B = 48 episodes', 'acceptance': str(root / 'acceptance-report.json')}
(root / 'batch-owner.json').write_text(json.dumps(owner, indent=2) + '\n')
print(json.dumps(owner), flush=True)
