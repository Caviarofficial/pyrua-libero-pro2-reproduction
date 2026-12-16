"""Create relocatable frozen runtime, verify the 68 slots and bind local inputs."""
import argparse
import json
from pathlib import Path
import shutil

from experiments.pyrua_reproduction.efficiency_v3.batch import digest
from experiments.pyrua_reproduction.efficiency_v3.selection import load_selection
from experiments.pyrua_reproduction.efficiency_v3.supervisor import validate_manifest

kit = Path(__file__).resolve().parent
repo = kit.parents[1]
plan_path = kit / 'stage3-plan.json'


def write(path, data):
    tmp = path.with_suffix('.new')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def slots():
    manifest = validate_manifest(plan_path)
    jobs = manifest['jobs']
    assert [j['block'] for j in jobs] == list(range(65, 133))
    assert len({j['slot']['slot'] for j in jobs}) == 68
    assert all(j['arm'] == 'K' and j['slot']['limit'] == '40' for j in jobs)
    return jobs


def prepare(runtime, official, out):
    jobs = slots()
    formal = runtime / 'formal-v2'
    repro = runtime / 'repro'
    shutil.copytree(repo / 'frozen-source', formal, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '.git'))
    shutil.copytree(kit / 'vendor/formal', formal, dirs_exist_ok=True)
    shutil.copytree(kit / 'vendor/repro', repro, dirs_exist_ok=True)
    roots = {'formal': formal, 'repro': repro, 'workspace': repo,
             'openpi_data': runtime / 'openpi-data'}
    inventory = json.loads((kit.parent/'pro2-full-20261213/frozen/1043-path-relative.json').read_text())
    assert len(inventory) == 1043
    paths = {}
    for rel, expected in inventory.items():
        root, filename = rel.split('/', 1)
        path = roots[root] / filename
        if not path.is_file() or digest(path) != expected:
            raise SystemExit(f'Frozen input missing or changed: {rel}')
        paths[str(path)] = expected
    acceptance = formal / 'acceptance-report.json'
    write(acceptance, {'source_hashes': paths})
    cfg = runtime / 'libero-config'
    cfg.mkdir(exist_ok=True)
    sim = official / 'simulator-source/libero'
    entries = {'assets': sim/'libero/assets', 'benchmark_root': sim/'libero',
               'datasets': sim/'datasets', 'init_states': sim/'libero/init_files',
               'bddl_files': official/'service-source/assets/bddl/libero-pro2.0-1680-v1'}
    (cfg/'config.yaml').write_text(''.join(f'{k}: {json.dumps(str(v))}\n' for k,v in entries.items()))
    selection = runtime / 'tp-selection.json'
    pilot = kit / 'tp-selection-evidence.json'
    write(selection, {'arm': 'TP', 'pilot_report': str(pilot), 'pilot_report_sha256': digest(pilot),
                      'decision_note': 'Use the frozen TP selected for the original confirmation. Vision prefetch disabled.'})
    load_selection(selection)
    out.mkdir(parents=True, exist_ok=True)
    grant = {'stage': 'confirm', 'plan_sha256': digest(plan_path), 'batch_root': str(out),
             'allow_model_weights': True, 'allow_real_provider': True,
             'frozen_acceptance_sha256': digest(acceptance), 'selection_sha256': digest(selection),
             'blocks': [j['block'] for j in jobs], 'max_attempts': 72, 'request_limit': 2880,
             'microdollar_limit': None, 'per_request_ceiling_microdollars': None,
             'continue_after_regression': True}
    path = out / 'scope.json'
    if path.exists():
        if json.loads(path.read_text()) != grant:
            raise SystemExit('Batch scope differs. Preserve existing results and use the original paths.')
    else:
        write(path, grant)
    print(f'Verified 1043 frozen inputs and {len(jobs)} TP-only slots.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list', action='store_true')
    p.add_argument('--runtime', type=Path)
    p.add_argument('--official', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.list:
        for j in slots():
            print(j['id'], j['slot']['slot'], j['slot']['max_steps'])
        return
    if not all((args.runtime, args.official, args.output)):
        p.error('Provide --runtime, --official and --output')
    prepare(args.runtime.resolve(), args.official.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
