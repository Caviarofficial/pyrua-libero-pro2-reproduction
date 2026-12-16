"""Dispatch a locked v3 batch through the unchanged baseline and candidate runners."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

from .batch import BatchJournal, digest
from .budget import authorized_cost
from .runner import UNSUPPORTED, episode_settings, get_slot
from .review import review_batch
from .selection import load_selection


PACKAGE = 'experiments.pyrua_reproduction'
LEGACY_DIR = Path(__file__).resolve().parents[1] / 'v2'
AUTH_FILE = Path('/tmp/pyrua-execution-codex-home/auth.json')


def validate_manifest(path):
    from .batch import prepare

    manifest = json.loads(path.read_text())
    expected = prepare(manifest['stage'], arms=manifest.get('arms'),
                       confirm_milestone=manifest.get('confirm_milestone'))
    if manifest != expected:
        raise ValueError('Batch differs from the registered schedule')
    for job in manifest['jobs']:
        if job['slot'] != get_slot(job['slot']['slot']):
            raise ValueError('Batch slot differs from the inventory')
    return manifest


def load_runtime():
    sys.path.insert(0, str(LEGACY_DIR))
    try:
        spec = importlib.util.spec_from_file_location('frozen_study_service_launcher', LEGACY_DIR / 'runtime.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(LEGACY_DIR))


class Supervisor:
    def __init__(self, *, python, baseline_cli, prefix_cli, prefix_proof, ceiling, selection=None, vision_proof=None, sam_checkpoint=None):
        self.python = str(python)
        self.baseline_cli = str(baseline_cli)
        self.prefix_cli = str(prefix_cli)
        self.prefix_proof = prefix_proof
        self.ceiling = ceiling
        self.selection = selection
        self.vision_proof = vision_proof
        self.sam_checkpoint = sam_checkpoint

    def command(self, job, out, *, services=None, home=None, permit=None):
        row = job['slot']
        arm = self.effective_arm(job['arm'])
        if arm == 'F':
            return [
                self.python, '-m', PACKAGE + '.pro2_bridge.model_runtime', 'B',
                '--out', str(out), '--suite', row['suite'], '--task', row['task_id'],
                '--seed', row['seed'],
            ]
        if arm not in {'R', 'T', 'P', 'TP'}:
            raise ValueError('K and KV require an independently locked selection before launch')
        codex = self.prefix_cli if arm in {'P', 'TP'} else self.baseline_cli
        argv = [
            self.python, '-m', PACKAGE + '.efficiency_v3.runner', '--slot', row['slot'],
            '--arm', arm, '--output', str(out), '--codex', codex,
        ]
        if services is not None:
            argv += ['--codex-home', str(home), '--vla', services['vla'], '--sam', services['sam3'],
                     '--authorized-run', str(permit)]
        if job['arm'] == 'KV':
            argv += ['--vision-proof', str(self.vision_proof), '--sam-checkpoint', str(self.sam_checkpoint)]
        if arm in {'P', 'TP'}:
            if self.prefix_proof is None:
                raise ValueError('P requires a verified prefix attestation')
            argv += ['--prefix-proof', str(self.prefix_proof)]
        return argv

    def effective_arm(self, arm):
        if arm in {'K', 'KV'}:
            if arm == 'KV' and (self.vision_proof is None or self.sam_checkpoint is None):
                raise ValueError('KV requires the actual SAM3 prefetch and L3 acceptance')
            if self.selection is None:
                raise ValueError('K requires a locked post-pilot arm selection')
            return self.selection
        return arm

    def launch(self, job, out):
        env = dict(os.environ)
        for setting in UNSUPPORTED:
            env.pop(f'PYRUA_PRO2_{setting}', None)
        env.update(episode_settings(job['slot']))
        env['CODEX_BIN'] = self.baseline_cli
        env['PYRUA_PYTHON'] = self.python
        if job['arm'] == 'F':
            # Keep the baseline transport, service startup and agent path intact.
            return self.run_child(self.command(job, out), env, out.parent)
        runtime = load_runtime()
        service_dir = out.parent / 'services'
        service_dir.mkdir()
        workspace = out / 'episode/workspace'
        # home_config needs an owned writable workspace path. It need not
        # already exist. Frozen play creates it before the CLI is launched.
        placeholder = SimpleNamespace(url='http://127.0.0.1:1')
        home = None
        owned = []
        try:
            home, user, _ = runtime.home_config(service_dir, placeholder, 'B', workspace)
            isolation = home / 'isolation.json'
            spec = json.loads(isolation.read_text())
            spec['writable'] = [str(user), str(workspace)]
            isolation.write_text(json.dumps(spec) + '\n')
            env['HOME'] = str(user)
            env['CODEX_HOME'] = str(home)
            env['PYRUA_AUDIT_DIR'] = str(out / 'state-audit')
            owned, endpoints = runtime.start_services(service_dir, env)
            permit = out.parent / 'episode-grant.json'
            document = {
                'slot': job['slot']['slot'], 'arm': self.effective_arm(job['arm']), 'output': str(out),
                'model': 'gpt-6-astra', 'limit': 40, 'permit_real_provider': True,
                'per_request_ceiling_microdollars': self.ceiling,
                'authorized_microdollars': int(job['slot']['limit']) * self.ceiling if self.ceiling is not None else None,
                'permit_vision_prefetch': job['arm'] == 'KV',
                'isolated_vision_resources': job['arm'] == 'KV',
            }
            permit.write_text(json.dumps(document, indent=2) + '\n')
            return self.run_child(self.command(job, out, services=endpoints, home=home, permit=permit),
                                  env, out.parent)
        finally:
            for process in reversed(owned):
                runtime.terminate(process)
            if home:
                (home / 'auth.json').unlink(missing_ok=True)
                if (home / 'sessions').is_dir():
                    shutil.copytree(home / 'sessions', out.parent / 'rollout-evidence')

    @staticmethod
    def run_child(argv, env, folder):
        import signal
        with (folder / 'driver.stdout').open('xb') as stdout, (folder / 'driver.stderr').open('xb') as stderr:
            child = subprocess.Popen(argv, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
            try:
                return child.wait(timeout=7350)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=5)
                raise


def load_grant(path, manifest_path, manifest, root):
    grant = json.loads(path.read_text())
    if (grant.get('plan_sha256') != digest(manifest_path)
            or grant.get('stage') != manifest['stage']
            or grant.get('batch_root') != str(root)
            or grant.get('allow_model_weights') is not True
            or grant.get('allow_real_provider') is not True):
        raise ValueError('Authorization does not match this exact batch')
    fields = ('max_attempts', 'request_limit')
    if any(type(grant.get(key)) is not int or grant[key] <= 0 for key in fields):
        raise ValueError('Missing positive authorization ceilings')
    authorized_cost(grant, 'microdollar_limit')
    blocks = grant.get('blocks')
    if not isinstance(blocks, list) or not blocks or not set(blocks) <= {j['block'] for j in manifest['jobs']}:
        raise ValueError('Authorization does not identify registered blocks')
    return grant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--baseline-cli', type=Path, default=LEGACY_DIR / 'isolated_codex.py')
    parser.add_argument('--prefix-proof', type=Path)
    parser.add_argument('--authorization', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--vision-proof', type=Path)
    parser.add_argument('--sam-checkpoint', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = validate_manifest(args.plan)
    grant = None if args.authorization is None else load_grant(args.authorization, args.plan, manifest, root)
    selected = None
    if args.selection:
        selection = load_selection(args.selection)
        if grant and grant.get('selection_sha256') != digest(args.selection):
            parser.error('Authorization does not include this candidate selection')
        selected = selection['arm']
    if grant and manifest['stage'] == 'vision':
        if (not args.vision_proof or not args.sam_checkpoint
                or grant.get('vision_proof_sha256') != digest(args.vision_proof)
                or grant.get('isolated_vision_resources') is not True):
            parser.error('The vision batch requires approved L3 evidence and isolated vision resources')
        from .sam_worker import validate_vision_candidate
        try:
            validate_vision_candidate(args.vision_proof, args.sam_checkpoint)
        except ValueError as exc:
            parser.error(str(exc))
    supervisor = Supervisor(python=args.python.resolve(), baseline_cli=args.baseline_cli.resolve(),
                            prefix_cli=Path(__file__).with_name('isolated_cli.py'),
                            prefix_proof=args.prefix_proof.resolve() if args.prefix_proof else None,
                            ceiling=0 if grant is None else grant['per_request_ceiling_microdollars'], selection=selected,
                            vision_proof=args.vision_proof, sam_checkpoint=args.sam_checkpoint)
    if grant is None:
        print(json.dumps({'stage': manifest['stage'], 'jobs': len(manifest['jobs']),
                          'first_command': supervisor.command(manifest['jobs'][0], root / 'planned/run'),
                          'real_provider': False}, indent=2))
        return
    if not AUTH_FILE.is_file():
        parser.error(f'Missing independent frozen CLI authentication at {AUTH_FILE}')
    if not os.environ.get('PYRUA_FORMAL_ROOT') or not os.environ.get('PYRUA_PRO2_URL', '').startswith('http://127.0.0.1:'):
        parser.error('Resolve the frozen runtime root and start the official loopback server first')
    if not os.environ.get('PYRUA_V3_MODEL_PREFLIGHT') or not os.environ.get('LIBERO_CONFIG_PATH'):
        parser.error('The formal launcher must provide the runtime and simulator preflight')
    if any(job['arm'] in {'K', 'KV'} for job in manifest['jobs']):
        for arm in {job['arm'] for job in manifest['jobs']}:
            supervisor.effective_arm(arm)
    # Bind source evidence to this run before ever launching a model.
    source = Path(os.environ['PYRUA_FORMAL_ROOT']) / 'acceptance-report.json'
    if grant.get('frozen_acceptance_sha256') != hashlib.sha256(source.read_bytes()).hexdigest():
        parser.error('The resolved frozen source manifest differs from the authorization')
    from .verify import verify_sources
    relocations = [(Path(old), Path(new)) for old, new in grant.get('frozen_path_maps', [])]
    checked = verify_sources(source, relocations)
    if len(checked) != 1043 or any(item['status'] != 'ok' for item in checked):
        parser.error('Frozen source verification failed before model startup')
    from .runtime_lock import capture
    evidence = capture(args, grant, source, config=Path(os.environ['LIBERO_CONFIG_PATH']) / 'config.yaml',
                       preflight=Path(os.environ['PYRUA_V3_MODEL_PREFLIGHT']))
    runtime = {k: grant[k] for k in ('max_attempts', 'request_limit', 'microdollar_limit')}
    authorized_reviews = grant.get('reviewed_regression_digests', [])
    if not isinstance(authorized_reviews, list) or any(
            not isinstance(value, str) or len(value) != 64 for value in authorized_reviews):
        parser.error('Expected an explicit list of reviewed regression digests')
    approved_unknown = grant.get('approved_unknown_attempts', [])
    if not isinstance(approved_unknown, list) or any(
            not isinstance(path, str) for path in approved_unknown):
        parser.error('Expected a list of explicitly approved technical attempt paths')
    keep_running = grant.get('continue_after_regression', False)
    if type(keep_running) is not bool:
        parser.error('Regression continuation must be explicitly enabled or disabled')
    with BatchJournal(root, manifest, **runtime, runtime_evidence=evidence,
                      approved_unknown_attempts=approved_unknown).locked() as journal:
        unresolved = review_batch(journal, authorized_reviews)
        if unresolved and not keep_running:
            raise SystemExit('Paired regression awaiting review: ' + ', '.join(map(str, unresolved)))
        while True:
            identifier = journal.next_job()
            if identifier is None:
                break
            job = journal.jobs[identifier]
            if job['block'] not in grant['blocks']:
                break
            calls = int(job['slot']['limit'])
            result = journal.run_attempt(
                identifier, supervisor.launch, reserve_requests=calls,
                reserve_microdollars=calls * supervisor.ceiling if supervisor.ceiling is not None else None,
            )
            if result is None:
                raise SystemExit('Technical attempt retained. Inspect logs before retrying the same slot.')
            print(json.dumps({'job': identifier, **result}, ensure_ascii=False), flush=True)
            unresolved = review_batch(journal, authorized_reviews, block=job['block'])
            if unresolved and not keep_running:
                raise SystemExit('Paired regression awaiting review: ' + ', '.join(map(str, unresolved)))


if __name__ == '__main__':
    main()
