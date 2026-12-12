"""Acceptance replay; no high-level model requests."""
import functools
import json
import os
from pathlib import Path
from pyrualean.hosts import rpent_libero as host
from rpent.utils.rpc.http_rpc import HttpRpcClient
root = Path(os.environ['PYRUA_FORMAL_ROOT'])
out = root / 'acceptance/fixed-replay-t2-s0'
if out.exists(): raise SystemExit('Replay output exists')
receipt = HttpRpcClient('http://127.0.0.1:19785').call('study.reset_rng', args=(0,), timeout_s=30)
host.boot = functools.partial(host.boot, vla_endpoint='http://127.0.0.1:19785', sam3_endpoint='http://127.0.0.1:19786')
result = host.run_episode(Path(os.environ['PYRUA_STUDY_ROOT']) / 'pyrua/examples/replay_object_swap_t2_s0.py', host.Cell('libero_object_swap', 2, 0, cuda_device=0), out, rpent_root=os.environ['RPENT_ROOT'])
(root / 'acceptance/fixed-replay-result.json').write_text(json.dumps({'rng_reset': receipt, 'result': result}, indent=2) + '\n')
print(json.dumps(result))
