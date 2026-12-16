"""Capture the execution identity before a paid batch starts an episode."""
import json
from os import environ
from pathlib import Path

from .batch import digest, prepare


def checkpoint_identity(sam, pi05):
    pi_files = sorted(file for file in pi05.rglob('*') if file.is_file())
    if not pi_files:
        raise ValueError('The Pi0.5 checkpoint directory is empty')
    entries = []
    for path in (sam, *pi_files):
        stat = path.stat()
        entries.append({'path': str(path.resolve()), 'bytes': stat.st_size,
                        'mtime_ns': stat.st_mtime_ns})
    return entries


def capture(args, grant, frozen_manifest, *, config, preflight):
    preflight = json.loads(preflight.read_text())
    if not preflight.get('offline_runtime_imports_ok') or preflight.get('weights_loaded') is not False:
        raise ValueError('Expected a successful no-weight runtime preflight')
    study = Path(__file__).resolve().parents[1]
    sources = []
    for area in ('efficiency_v3', 'pro2_bridge', 'v2'):
        folder = study / area
        sources.extend(path for path in folder.iterdir()
                       if path.is_file() and path.suffix in {'.py', '.sh'}
                       and not path.name.startswith(('test_', 'probe_')))
    attested = {
        'frozen_acceptance': frozen_manifest,
        'libero_config': config,
        'python': args.python,
        'baseline_cli': args.baseline_cli,
        'prefix_proof': args.prefix_proof,
        'selection': args.selection,
        'vision_proof': args.vision_proof,
    }
    if environ.get('PYRUA_V3_CATALOG_SERVER'):
        catalog = Path(environ['PYRUA_V3_CATALOG_SERVER'])
        attested['catalog_server'] = catalog
        attested['catalog_motion_audit'] = catalog.with_name('motion_audit.py')
    pilot_tasks = None
    if args.selection is not None:
        selection = json.loads(args.selection.read_text())
        pilot_path = Path(selection['pilot_report']).resolve()
        if digest(pilot_path) != selection['pilot_report_sha256']:
            raise ValueError('Pilot report changed after arm selection')
        attested['pilot_report'] = pilot_path
        pilot = json.loads(pilot_path.read_text())
        if pilot.get('stage') in {'exit', 'ablation'} and 'attempts' in pilot:
            slots = {job['slot']['slot']: job['slot'] for job in prepare(pilot['stage'])['jobs']}
            attempted = [slots[row['slot']] for row in pilot['attempts']]
            pilot_tasks = [list(key) for key in sorted({(slot['suite'], slot['task_id']) for slot in attempted})]
    return {
        'inputs': {name: {'path': str(path.resolve()), 'sha256': digest(path)}
                   for name, path in attested.items() if path is not None},
        'sources': {path.relative_to(study).as_posix(): digest(path) for path in sorted(sources)},
        'cli_version': preflight['cli_version'],
        'modules': {row['name']: str(Path(row['origin']).resolve()) if row['origin'] else None
                    for row in preflight['modules']},
        'checkpoint_identity': checkpoint_identity(
            Path(preflight['sam_checkpoint']['path']), Path(preflight['pi05_checkpoint']['path'])),
        'pilot_task_keys': pilot_tasks,
        'per_request_ceiling_microdollars': grant['per_request_ceiling_microdollars'],
    }
