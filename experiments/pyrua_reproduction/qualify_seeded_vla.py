"""Qualify real-model output repeatability on an idle study-only VLA service.

Never run this against the active development service: it deliberately resets
its RNG and makes several inference calls. No robot/environment actions occur.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rpent.robots.components.pi05_vla_client import _encode_obs_libero
from rpent.utils.rpc.http_rpc import HttpRpcClient

parser = argparse.ArgumentParser()
parser.add_argument('--observation', type=Path, required=True)
parser.add_argument('--endpoint', required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--seed', type=int, default=20261211)
args = parser.parse_args()
if args.out.exists():
    raise SystemExit('Qualification output already exists')
metadata = json.loads((args.observation / 'observation.json').read_text())
with np.load(args.observation / 'observation.npz', allow_pickle=False) as archive:
    obs = {key: archive[key] if key in archive.files else None for key in
           ['main_images', 'wrist_images', 'extra_view_images', 'states']}
obs['task_descriptions'] = metadata['task_descriptions']
wire_obs = _encode_obs_libero(obs)
client = HttpRpcClient(args.endpoint)
receipts = []
actions = []
for seed in [args.seed, args.seed, args.seed + 1]:
    receipt = client.call('study.reset_rng', args=(seed,), timeout_s=30)
    receipts.append(receipt)
    actions.append(np.asarray(client.call('vla.predict', args=(wire_obs, {'mode': 'eval'}), timeout_s=120)))
if not all(a.shape == actions[0].shape and np.isfinite(a).all() for a in actions):
    raise ValueError('Nonfinite or inconsistent action output')
args.out.mkdir(parents=True)
np.savez_compressed(args.out / 'actions.npz', first=actions[0], repeated=actions[1], different_seed=actions[2])
report = {'seed': args.seed, 'endpoint': args.endpoint, 'rng_receipts': receipts,
          'observation_sha256': hashlib.sha256((args.observation / 'observation.npz').read_bytes()).hexdigest(),
          'action_shape': list(actions[0].shape),
          'same_seed_bitwise_equal': np.array_equal(actions[0], actions[1]),
          'same_seed_max_abs_delta': float(np.max(np.abs(actions[0] - actions[1]))),
          'same_seed_equal_at_1e_6': bool(np.allclose(actions[0], actions[1], rtol=0, atol=1e-6)),
          'different_seed_max_abs_delta': float(np.max(np.abs(actions[0] - actions[2]))),
          'environment_actions': 0,
          'scope': 'One real observation, same model and hardware; does not guarantee deterministic multi-step trajectories'}
(args.out / 'qualification.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report))
if not report['same_seed_equal_at_1e_6']:
    raise SystemExit('Real-model RNG qualification failed; do not dispatch validation')
