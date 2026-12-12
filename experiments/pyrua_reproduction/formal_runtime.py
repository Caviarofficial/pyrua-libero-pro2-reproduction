"""Run an isolated config probe or one acceptance episode through the call gate."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import time
import tempfile
from pathlib import Path
from request_guard import RequestGuard

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['PYRUA_FORMAL_ROOT'])
STUDY = Path(os.environ['PYRUA_STUDY_ROOT'])
CATALOG = STUDY / 'pyrua/src/pyrualean/codex-catalog-gpt-6-astra-fallback.json'

def home_config(out, guard):
    home = Path(tempfile.mkdtemp(prefix='pyrua-formal-codex-'))
    (out / 'codex-home-location.txt').write_text(str(home) + '\n')
    auth = Path('/tmp/pyrua-execution-codex-home/auth.json')
    # Credentials copied only; no auth data enters experiment logs.
    shutil.copyfile(auth, home / 'auth.json')
    (home / 'auth.json').chmod(0o600)
    auth_mode = json.loads(auth.read_text()).get('auth_mode')
    if auth_mode not in {'chatgpt', 'apikey'}:
        raise RuntimeError('Unrecognized auth mode; do not infer a destination')
    guard.upstream = 'https://chatgpt.com/backend-api/codex' if auth_mode == 'chatgpt' else 'https://api.openai.com/v1'
    config = f'''model = "gpt-6-astra"
model_provider = "study_guard"
model_reasoning_effort = "high"
model_auto_compact_token_limit = 945000
model_catalog_json = {json.dumps(str(CATALOG))}
approval_policy = "never"
project_doc_max_bytes = 0
[features]
memories = false
shell_snapshot = false
apps = false
plugins = false
[model_providers.study_guard]
name = "OpenAI"
base_url = "{guard.url}"
requires_openai_auth = true
wire_api = "responses"
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
'''
    (home / 'config.toml').write_text(config)
    (out / 'codex-config.toml').write_text(config)
    return home, auth_mode

def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['probe', 'A', 'B'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--suite', default='libero_spatial_swap')
    p.add_argument('--task', type=int, default=7)
    p.add_argument('--seed', type=int, default=2)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    limit = 1 if a.mode == 'probe' else 40
    guard = RequestGuard('https://chatgpt.com/backend-api/codex', limit, a.out / 'requests.jsonl')
    guard.start()
    process = None
    try:
        home, auth_mode = home_config(a.out, guard)
        env = {**os.environ, 'CODEX_HOME': str(home), 'NO_PROXY': '127.0.0.1,localhost', 'no_proxy': '127.0.0.1,localhost'}
        python, codex = env['PYRUA_PYTHON'], env['CODEX_BIN']
        output = a.out / 'episode'
        if a.mode == 'probe':
            command = [codex, 'exec', '--skip-git-repo-check', '--json', '--sandbox', 'read-only', 'Reply with exactly CONFIG_OK. Do not use tools.']
            cwd = a.out
        else:
            from rpent.utils.rpc.http_rpc import HttpRpcClient
            receipt = HttpRpcClient('http://127.0.0.1:19785').call('study.reset_rng', args=(a.seed,), timeout_s=30)
            (a.out / 'vla-reset.json').write_text(json.dumps(receipt, indent=2) + '\n')
            common = ['--suite', a.suite, '--task', str(a.task), '--seed', str(a.seed), '--model', 'gpt-6-astra', '--cuda-device', '0', '--vla-endpoint', 'http://127.0.0.1:19785', '--sam3-endpoint', 'http://127.0.0.1:19786']
            if a.mode == 'A':
                memory = a.out / 'empty-memory'
                (memory / 'global').mkdir(parents=True)
                (memory / 'MEMORY.md').touch()
                # Generic clean guides only; no task/suite corpus.
                for guide in (Path(env['RPENT_ROOT']) / 'robots/libero/guides').glob('*.md'):
                    shutil.copyfile(guide, memory / 'global' / guide.name)
                command = [python, '-m', 'rpent.cli.main', '--robot', 'libero', *common, '--planner', 'codex', '--reasoning-effort', 'high', '--max-turns', '100000', '--planner-timeout-s', '7200', '--memory-profile', 'local', '--memory-dir', str(memory), '--output-dir', str(output)]
                cwd = Path(env['RPENT_ROOT'])
            else:
                command = [python, '-m', 'pyrualean', 'play', '--robot', 'libero', '--arm', 'cells', '--runtime', 'codex', *common, '--reasoning', 'high', '--primitives', 'full', '--guides', '--images', 'on-demand', '--feedback', 'pure', '--max-turns', '100000', '--budget-s', '7200', '--codex-bin', codex, '--codex-home', str(home), '--out', str(output)]
                cwd = STUDY / 'pyrua'
        manifest = {'mode': a.mode, 'command': command, 'cwd': str(cwd), 'auth_mode': auth_mode, 'upstream': guard.upstream, 'model': 'gpt-6-astra', 'reasoning': 'high', 'model_call_limit': limit, 'cell_message_secondary_limit': 100000, 'wall_clock_s': 7200, 'auto_compact_token_limit': 945000, 'codex_version': subprocess.check_output([codex, '--version'], text=True).strip(), 'started_unix': time.time()}
        (a.out / 'launch.json').write_text(json.dumps(manifest, indent=2) + '\n')
        with (a.out / 'stdout.log').open('wb') as stdout, (a.out / 'stderr.log').open('wb') as stderr:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
            try: returncode = process.wait(timeout=180 if a.mode == 'probe' else 7350)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                returncode = process.wait(timeout=30)
        rows = [json.loads(line) for line in guard.ledger.read_text().splitlines()] if guard.ledger.exists() else []
        summary = {'mode': a.mode, 'returncode': returncode, 'forwarded_attempts': guard.forwarded, 'denied': guard.denied, 'completed_receipts': sum(row['event'] == 'response_completed' for row in rows), 'errors': [row for row in rows if row['event'] in {'transport_error', 'upstream_error'}], 'stop_reason': 'call_budget' if guard.denied else 'runtime_exit', 'finished_unix': time.time()}
        summary['transport_passed'] = summary['completed_receipts'] == guard.forwarded and not summary['errors'] and 0 < guard.forwarded <= limit
        (a.out / 'transport-report.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary), flush=True)
        if not summary['transport_passed']: raise SystemExit(1)
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        guard.close()

if __name__ == '__main__': main()
