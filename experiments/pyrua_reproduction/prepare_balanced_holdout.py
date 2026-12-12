"""Freeze a balanced order amendment before any heldout episode is observed."""
import collections
import datetime
import hashlib
import json
import platform
import random
from pathlib import Path
import os

here = Path(__file__).resolve().parent
source = here / 'allocation.json'
output = here / 'holdout-allocation-balanced.json'
root = Path(os.environ['PYRUA_STUDY_ROOT'])
if output.exists():
    raise SystemExit('Balanced schedule already frozen; do not regenerate')
if (root / 'holdout').exists() and any((root / 'holdout').iterdir()):
    raise SystemExit('Holdout output already exists: cannot amend order after observation')
original = json.loads(source.read_text())
rows = [r for r in original['rows'] if r['split'] == 'holdout']
roster = collections.defaultdict(set)
for row in rows:
    roster[(row['suite'], row['task'])].add(row['seed'])
seed = 2026121103
rng = random.Random(seed)
pairs = []
for suite in sorted({key[0] for key in roster}):
    tasks = sorted(key[1] for key in roster if key[0] == suite)
    assert len(tasks) == 2
    first_counts = [1, 2]
    rng.shuffle(first_counts)
    for task, b_first in zip(tasks, first_counts):
        seeds = sorted(roster[(suite, task)])
        assert len(seeds) == 3
        rng.shuffle(seeds)
        orders = ['BC'] * b_first + ['CB'] * (3 - b_first)
        rng.shuffle(orders)
        for env_seed, order in zip(seeds, orders):
            key = f'{suite}/task{task}/seed{env_seed}'
            policy_seed = int.from_bytes(hashlib.sha256(('policy-noise-v1/' + key).encode()).digest()[:4], 'big')
            pairs.append({'suite': suite, 'task': task, 'seed': env_seed,
                          'order': order, 'policy_seed': policy_seed})
rng.shuffle(pairs)
revised = []
for pair_index, pair in enumerate(pairs):
    for position, arm in enumerate(pair['order']):
        revised.append({'split': 'holdout', 'suite': pair['suite'], 'task': pair['task'],
                        'seed': pair['seed'], 'arm': arm, 'pair_index': pair_index,
                        'position_in_pair': position, 'policy_seed': pair['policy_seed']})
identity = lambda r: (r['suite'], r['task'], r['seed'], r['arm'])
assert collections.Counter(map(identity, rows)) == collections.Counter(map(identity, revised))
assert collections.Counter(p['order'] for p in pairs) == {'BC': 12, 'CB': 12}
for suite in {p['suite'] for p in pairs}:
    assert collections.Counter(p['order'] for p in pairs if p['suite'] == suite) == {'BC': 3, 'CB': 3}
for suite, task in roster:
    assert {p['order'] for p in pairs if (p['suite'], p['task']) == (suite, task)} == {'BC', 'CB'}
record = {
    'created_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    'status': 'frozen_before_holdout_dispatch', 'order_seed': seed,
    'source_allocation_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'python_version': platform.python_version(),
    'reason': 'Original independent coin flips yielded BC=16, CB=8 and some tasks with only one order. Amend order only to implement the planned balance.',
    'changes': 'Same 8 tasks, 3 environment seeds and both B/C arms; pair order and within-pair order only. Original allocation retained unchanged.',
    'policy_seed_rule': 'First four bytes, big-endian, SHA256(policy-noise-v1/suite/taskN/seedN); identical for B/C; seed restoration must be qualified and logged.',
    'dispatch_gates': ['Complete development diagnosis', 'Candidate passes original eligibility gate',
                       'Patch frozen with tests and diff', 'Real-model RNG qualification passes',
                       'Semantic exposure audit and exact initial-observation checks'],
    'inference_scope': '8 task clusters with repeated seeds; do not count 24 pairs as 24 independent task-generalization replicates.',
    'pairs': pairs, 'rows': revised}
output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
(root / 'holdout-allocation-balanced.json').write_bytes(output.read_bytes())
print(json.dumps({'instances_preserved': len(pairs), 'rows': len(revised),
                  'BC': 12, 'CB': 12, 'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}))
