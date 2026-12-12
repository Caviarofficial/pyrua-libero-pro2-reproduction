"""Exercise installed Codex against an offline looping function-call model."""
import argparse
import json
import os
import subprocess
import threading
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from request_guard import RequestGuard
from pyrualean.mcp_server import ArmMcpServer

class TickToolkit:
    def __init__(self): self.ticks = 0
    def get_tools_spec(self):
        return [{'name': 'tick', 'description': 'Increment the offline acceptance counter.', 'input_schema': {'type': 'object', 'properties': {}, 'additionalProperties': False}}]
    def execute_tool(self, name, arguments):
        assert name == 'tick'
        self.ticks += 1
        return SimpleNamespace(content_blocks=[{'type': 'text', 'text': 'tick recorded'}], result={})

def qualify(codex, out, limit, runtime, tools_per_response=1):
    out.mkdir(parents=True, exist_ok=False)
    toolkit = TickToolkit()
    mcp = ArmMcpServer(toolkit, annotations={'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False})
    mcp.start()
    requests = []
    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(payload)
            (out / 'mock-tools.json').write_text(json.dumps(payload.get('tools'), indent=2))
            tools = payload['tools']
            names = [t.get('name', '') for t in tools]
            namespace = next(t['name'] for t in tools if t.get('type') == 'namespace' and any(f.get('name') == 'tick' for f in t.get('tools', [])))
            name = 'tick'
            i = len(requests)
            item = {'id': f'fc_{i}', 'type': 'function_call', 'call_id': f'call_{i}', 'name': name, 'namespace': namespace, 'arguments': '{}', 'status': 'completed'}
            response = {'id': f'resp_{i}', 'object': 'response', 'created_at': 1, 'status': 'completed', 'output': [item, {**item, 'id': f'fc_{i}_second', 'call_id': f'call_{i}_second'}] if tools_per_response == 2 else [item], 'usage': {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15, 'input_tokens_details': {'cached_tokens': 0}, 'output_tokens_details': {'reasoning_tokens': 0}}}
            events = [{'type': 'response.created', 'response': {**response, 'status': 'in_progress', 'output': []}}]
            for output_index, current in enumerate(response['output']):
                events += [
                    {'type': 'response.output_item.added', 'output_index': output_index, 'item': {**current, 'arguments': '', 'status': 'in_progress'}},
                    {'type': 'response.function_call_arguments.delta', 'item_id': current['id'], 'output_index': output_index, 'delta': '{}'},
                    {'type': 'response.output_item.done', 'output_index': output_index, 'item': current}]
            events.append({'type': 'response.completed', 'response': response})
            data = ''.join('event: ' + e['type'] + '\ndata: ' + json.dumps(e) + '\n\n' for e in events).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    backend = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    guard = RequestGuard(f'http://127.0.0.1:{backend.server_port}', limit, out / 'requests.jsonl', mock=True)
    guard.start()
    home = Path(tempfile.mkdtemp(prefix='pyrua-v2-offline-'))
    (out / 'codex-home-location.txt').write_text(str(home) + '\n')
    config = f'''model = "gpt-6-astra"
model_provider = "study_guard"
approval_policy = "never"
model_reasoning_effort = "high"
model_auto_compact_token_limit = 945000
[model_providers.study_guard]
name = "OpenAI"
base_url = "{guard.url}"
requires_openai_auth = true
wire_api = "responses"
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
[mcp_servers.pyrualean]
url = "{mcp.url}"
[features]
memories = false
shell_snapshot = false
image_generation = false
apps = false
plugins = false
'''
    (home / 'config.toml').write_text(config)
    (home / 'auth.json').write_text(json.dumps({'auth_mode': 'apikey', 'OPENAI_API_KEY': 'offline-dummy'}))
    catalog = Path(os.environ['PYRUA_FORMAL_ROOT']) / 'pyrua/src/pyrualean/codex-catalog-gpt-6-astra-fallback.json'
    (home / 'isolation.json').write_text(json.dumps({'cwd': str(out), 'read_only': [str(catalog)], 'writable': [str(out)]}))
    command = [codex, 'exec', '--skip-git-repo-check', '--json', '-c', 'project_doc_max_bytes=0', '-c', f'model_catalog_json={json.dumps(str(catalog))}', '--sandbox', 'read-only', 'Call the tick MCP tool repeatedly.']
    try:
        if runtime == 'cli':
            proc = subprocess.run(command, cwd=out, env={**os.environ, 'CODEX_HOME': str(home)}, capture_output=True, timeout=60)
        else:
            import openai_codex
            from openai_codex.generated.v2_all import ReasoningEffort
            cfg = openai_codex.CodexConfig(codex_bin=codex, cwd=str(out), env={**os.environ, 'CODEX_HOME': str(home)}, config_overrides=('project_doc_max_bytes=0', f'model_catalog_json={json.dumps(str(catalog))}'))
            rows = []
            with openai_codex.Codex(config=cfg) as client:
                thread_obj = client.thread_start(approval_mode=openai_codex.ApprovalMode.deny_all, sandbox=openai_codex.Sandbox.full_access, model='gpt-6-astra')
                turn = thread_obj.turn('Call tick repeatedly.', model='gpt-6-astra', effort=ReasoningEffort.high)
                for event in turn.stream(): rows.append(str(event))
            proc = SimpleNamespace(returncode=1 if guard.denied else 0, stdout='\n'.join(rows).encode(), stderr=b'')
        (out / 'events.jsonl').write_bytes(proc.stdout)
        (out / 'stderr.log').write_bytes(proc.stderr)
        report = {'runtime': runtime, 'limit': limit, 'upstream_requests': len(requests), 'executed_ticks': toolkit.ticks, 'denied': guard.denied, 'returncode': proc.returncode, 'real_model_calls': 0}
        report['passed'] = len(requests) == limit and toolkit.ticks == limit * tools_per_response and guard.denied >= 1
        (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)
        if not report['passed']: raise RuntimeError('Request-boundary qualification failed')
    finally:
        guard.close(); backend.shutdown(); backend.server_close(); mcp.stop()

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--codex', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    for runtime in ['cli', 'sdk']:
        for n in [1, 2, 40]: qualify(a.codex, a.out / f'{runtime}-limit-{n}', n, runtime)
