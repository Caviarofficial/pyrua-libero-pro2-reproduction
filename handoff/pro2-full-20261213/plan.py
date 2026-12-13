"""Build and prioritize the exact official catalogue, without submitting jobs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
SEEDS = ((142, 0), (143, 1), (144, 2), (145, 3))
ORDER_SEED = 20261213
QUALIFIED_CASES = {'BASE', 'D07', 'D10'}


def content_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n').replace(b'\r', b'\n')).hexdigest()


def uid(row):
    return '{suite}/t{base_task_id}/s{seed}-i{init_state_id}/{case_id}'.format(**row)


def select_rows(plan, row_file):
    rows = plan['runs']
    if row_file is None:
        return rows
    ids = row_file.read_text(encoding='utf-8').split()
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Row selection must contain unique, nonempty IDs')
    wanted = set(ids)
    selected = [row for row in rows if row['id'] in wanted]
    missing = wanted.difference(row['id'] for row in selected)
    if missing:
        raise ValueError(f'Unknown row IDs: {sorted(missing)}')
    return selected


def generate(scope, data=HERE / 'catalog'):
    manifest = data / 'task_manifest.json'
    split_path = data / 'benchmark_split_v1.json'
    catalog = json.loads(manifest.read_text())
    split = json.loads(split_path.read_text())
    held = {(suite, task) for suite, tasks in split['splits']['test'].items() for task in tasks}
    rows = []
    for entry in catalog['tasks']:
        is_held = (entry['suite'], entry['base_task_id']) in held
        if (scope == 'test' and not is_held) or (scope == 'train' and is_held):
            continue
        for seed, init in SEEDS:
            row = dict(entry, split='test' if is_held else 'train', seed=seed, init_state_id=init)
            row['id'] = uid(row)
            row['stage'] = (0 if row['case_id'] in QUALIFIED_CASES else 1) + (0 if is_held else 2)
            rows.append(row)
    rng = random.Random(ORDER_SEED)
    groups = {}
    for row in rows:
        groups.setdefault((row['stage'], row['suite'], row['base_task_id'], row['seed']), []).append(row)
    order = list(groups)
    rng.shuffle(order)
    order.sort(key=lambda key: key[0])
    arranged = []
    for key in order:
        rng.shuffle(groups[key])
        arranged.extend(groups[key])
    cases = {'test':339,'train':1349,'all':1688}[scope]
    assert len(arranged) == len({r['id'] for r in arranged}) == cases*4
    return dict(scope=scope, manifest_version=catalog['manifest_version'],
                task_manifest_sha256=content_hash(manifest), split_sha256=content_hash(split_path),
                allocation_seed=ORDER_SEED, seed_init_pairs=SEEDS,
                counts=dict(Counter(r['split']+'_'+r['case_kind'] for r in arranged)),
                stages=dict(Counter(r['stage'] for r in arranged)), runs=arranged)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--scope', choices=('all','test','train'), default='all')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--catalog', type=Path, default=HERE / 'catalog', help='Pinned official service assets directory')
    a = cli.parse_args()
    matrix = generate(a.scope, a.catalog)
    a.out.write_text(json.dumps(matrix, indent=2)+'\n')
    print(json.dumps({k:v for k,v in matrix.items() if k!='runs'}, indent=2))
