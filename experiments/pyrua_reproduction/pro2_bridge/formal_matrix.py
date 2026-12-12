"""Validate the full Long matrix before selecting an authorized task batch."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

CASES = ('BASE', 'D07', 'D10')


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def freeze_check(formal_root):
    source_hashes = load(formal_root / 'acceptance-report.json')['source_hashes']
    mismatches = [name for name, digest in source_hashes.items()
                  if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest]
    if mismatches:
        raise ValueError(f'Frozen baseline changed: {mismatches}')
    return len(source_hashes)


def qualify(matrix_path, catalog_path, formal_root, output, task, base_seed=None, registered=None):
    matrix = load(matrix_path)
    catalog = load(catalog_path)
    assert matrix['task_manifest_version'] == catalog['task_manifest_version']
    assert matrix['manifest_sha256'] == catalog['task_manifest_sha256']
    live = {(r['task_id'], r['case_id']): r for r in catalog['tasks'] if r['suite'] == 'libero_10'}
    expected = set(itertools.product(range(10), ((142, 0), (143, 1)), CASES))
    rows = sorted(matrix['runs'], key=lambda row: row['order'])
    assert [r['order'] for r in rows] == list(range(1, 61))
    assert {(r['base_task_id'], (r['seed'], r['init_state_id']), r['case_id']) for r in rows} == expected
    archives = matrix_path.parent / 'long-no-model-acceptance'
    fingerprints = {}
    for row in rows:
        task_id, case, seed = (row[k] for k in ('base_task_id', 'case_id', 'seed'))
        official = live[task_id, case]
        assert row['suite'] == 'libero_10'
        assert official['max_steps'] == row['max_steps'] == 520
        assert official['bddl_sha256'] == row['bddl_sha256']
        archive = load(archives / f't{task_id}-s{seed}.json')
        approved = next(c for c in archive['configuration'] if c['case_id'] == case)
        assert approved == row
        saved = archive['official'][case]['reset']
        assert saved['perturbation_plan']['seed'] == seed
        finger = saved['initial_state_fingerprint']
        assert len(bytes.fromhex(finger)) == 32
        assert fingerprints.setdefault((task_id, seed), finger) == finger
        row['initial_state_fingerprint'] = finger
    reused = []
    if task is not None:
        selected = [row for row in rows if row['base_task_id'] == task]
        assert len(selected) == 6
    else:
        table = load(registered)
        assert table['passed'] and table['planned'] == 60
        completed = {row['order']: row for row in table['rows']}
        assert len(completed) == table['registered'] == len(table['rows'])
        assert set(completed) <= set(range(1, 61))
        requested = rows
        if base_seed is not None:
            requested = [row for row in rows if row['seed'] == base_seed and row['case_id'] == 'BASE']
            assert len(requested) == 10
        selected = []
        for row in requested:
            previous = completed.get(row['order'])
            if previous is None:
                selected.append(row)
            else:
                assert all(previous[key] == value for key, value in row.items())
                reused.append(row)
    report = dict(passed=True, catalog_entries_checked=len({(r['base_task_id'], r['case_id']) for r in rows}),
                  checked_rows=len(rows), paired_initial_states=len(fingerprints), selected=selected, reused=reused,
                  frozen_sources_checked=freeze_check(formal_root), verified_matrix=rows)
    save(output / 'matrix-preflight.json', report)
    (output / 'execution-order.txt').write_text(''.join(
        '{} {} {} {} {} {}\n'.format(*(row[k] for k in (
            'base_task_id', 'seed', 'init_state_id', 'case_id', 'max_steps', 'initial_state_fingerprint')))
        for row in selected))
    print(f'Offline matrix verified: {len(rows)} rows, {len(fingerprints)} paired initial states; selected {len(selected)}, reused {len(reused)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('matrix', type=Path)
    parser.add_argument('catalog', type=Path)
    parser.add_argument('formal_root', type=Path)
    parser.add_argument('output', type=Path)
    batch = parser.add_mutually_exclusive_group(required=True)
    batch.add_argument('--task', type=int, choices=range(10))
    batch.add_argument('--base-seed', type=int, choices=(142, 143))
    batch.add_argument('--remaining', action='store_true')
    parser.add_argument('--registered', type=Path)
    args = parser.parse_args()
    if args.task is None and args.registered is None:
        parser.error('--base-seed and --remaining require --registered')
    qualify(args.matrix, args.catalog, args.formal_root, args.output, args.task, args.base_seed, args.registered)
