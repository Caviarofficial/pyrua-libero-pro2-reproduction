"""Exercise the candidate with frozen MCP, an official session and a mock planner."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Thread

from .closure import EpisodeClosure
from .guard import ResponseGuard
from .play_adapter import PlayAdapter
from .mcp_delivery import watch_tool_delivery
from .pro2_terminal import bind_steps
from .terminal import Phase


PLANNER = """
import sys, urllib.request, json
guard, mcp = sys.argv[1:]
def post(url, body, headers={}):
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                    headers={'Content-Type': 'application/json', **headers})
    with urllib.request.urlopen(request, timeout=240) as response:
        return response.read()
body = {'input': [], 'tools': []}
assert b'response.completed' in post(guard, body)
reply = post(mcp, {'jsonrpc': '2.0', 'id': 42, 'method': 'tools/call',
                   'params': {'name': 'python', 'arguments': {}}},
             {'Accept': 'application/json, text/event-stream'})
print(json.loads(reply)['result']['content'][0]['text'], flush=True)
assert b'response.completed' in post(guard, body)
"""


def run_case(url, out, *, steps, actions, expected, spec, frozen_cli=None, tools_only=False):
    import httpx
    import numpy as np
    import uvicorn
    from libero_remote import RemoteLiberoEnv
    from pyrualean.mcp_server import _build_asgi_app
    from pyrualean.play import codex_catalog_flags

    events = []
    reached_upstream = []

    class MockResponses(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers['Content-Length']))
            reached_upstream.append(self.path)
            index = len(reached_upstream)
            response = {'id': f'mock-{index}', 'object': 'response', 'created_at': 1,
                        'status': 'completed', 'output': [],
                        'usage': {'input_tokens': 10, 'output_tokens': 1, 'total_tokens': 11,
                                  'input_tokens_details': {'cached_tokens': 0},
                                  'output_tokens_details': {'reasoning_tokens': 0}}}
            messages = []
            if frozen_cli:
                from .wire import decode
                payload = decode(raw, self.headers.get('Content-Encoding', 'identity'))
                if tools_only:
                    outer = payload.get('tools', [])
                    assert len(outer) == 1 and outer[0]['name'] == 'mcp__pyrualean'
                    assert {tool['name'] for tool in outer[0]['tools']} == {'python', 'finish'}
                    (out / 'tool-schema-names.json').write_text(json.dumps(
                        [tool['name'] for tool in outer[0]['tools']]) + '\n')
                if index == 1:
                    namespace = next(tool['name'] for tool in payload.get('tools', [])
                                     if tool.get('type') == 'namespace' and
                                     any(f.get('name') == 'python' for f in tool.get('tools', [])))
                    item = {'id': 'fc_1', 'type': 'function_call', 'call_id': 'call_1',
                            'name': 'python', 'namespace': namespace, 'arguments': '{}',
                            'status': 'completed'}
                    messages.extend([
                        {'type': 'response.output_item.added', 'output_index': 0,
                         'item': {**item, 'arguments': '', 'status': 'in_progress'}},
                        {'type': 'response.function_call_arguments.delta', 'output_index': 0,
                         'item_id': 'fc_1', 'delta': '{}'},
                        {'type': 'response.output_item.done', 'output_index': 0, 'item': item},
                    ])
                    response['output'] = [item]
                else:
                    item = {'id': 'msg_2', 'type': 'message', 'role': 'assistant',
                            'status': 'completed', 'content': [{'type': 'output_text',
                                                                'text': 'Fixture done', 'annotations': []}]}
                    messages.extend([
                        {'type': 'response.output_item.added', 'output_index': 0,
                         'item': {**item, 'content': [], 'status': 'in_progress'}},
                        {'type': 'response.output_text.delta', 'item_id': 'msg_2',
                         'output_index': 0, 'content_index': 0, 'delta': 'Fixture done'},
                        {'type': 'response.output_item.done', 'output_index': 0, 'item': item},
                    ])
                    response['output'] = [item]
                messages.insert(0, {'type': 'response.created',
                                    'response': {**response, 'status': 'in_progress', 'output': []}})
            messages.append({'type': 'response.completed', 'response': response})
            body = ''.join(f"event: {row['type']}\ndata: {json.dumps(row)}\n\n"
                           for row in messages).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with RemoteLiberoEnv(url, timeout=45) as remote:
        remote.reset(**spec, max_steps=steps, control_mode='relative',
                     camera_height=1024, camera_width=1024)
        closure = EpisodeClosure(remote.episode_id, remote.session_id, events.append)
        bind_steps(remote, closure)

        class Toolkit:
            def get_tools_spec(self):
                return [{'name': name, 'input_schema': {'type': 'object'}} for name in ('python', 'finish')]

            def execute_tool(self, name, _arguments):
                if name != 'python':
                    raise ValueError('Unexpected tool')
                for action in actions:
                    _, _, terminated, truncated, info = remote.step(np.asarray(action, dtype='float32'))
                    if terminated or truncated:
                        break
                return json.dumps({'terminated': terminated, 'truncated': truncated,
                                   'success': info['success'], 'step': remote.next_step_index})

        app = watch_tool_delivery(_build_asgi_app(Toolkit(), annotations={
            'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False,
        }), closure)
        with socket.socket() as listener, ThreadingHTTPServer(('127.0.0.1', 0), MockResponses) as upstream:
            listener.bind(('127.0.0.1', 0))
            mcp = uvicorn.Server(uvicorn.Config(app, log_level='warning'))
            worker = Thread(target=mcp.run, kwargs={'sockets': [listener]}, daemon=True)
            worker.start()
            mock = Thread(target=upstream.serve_forever, daemon=True)
            mock.start()
            mcp_url = f'http://127.0.0.1:{listener.getsockname()[1]}/mcp/'
            try:
                init = {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize',
                        'params': {'protocolVersion': '2024-11-05', 'capabilities': {},
                                   'clientInfo': {'name': 'v3-fixed-fixture', 'version': '1'}}}
                with httpx.Client(transport=httpx.HTTPTransport(retries=10),
                                  timeout=httpx.Timeout(10, connect=1), trust_env=False) as client:
                    response = client.post(mcp_url, json=init, headers={'Accept': 'application/json'})
                    response.raise_for_status()
                    if 'result' not in response.json():
                        raise RuntimeError('Frozen MCP did not initialize')
                upstream_url = f'http://127.0.0.1:{upstream.server_port}'
                if frozen_cli:
                    home = (out / 'cli-home').resolve()
                    home.mkdir()
                    workspace = (out / 'workspace').resolve()
                    workspace.mkdir()
                    catalog_args = codex_catalog_flags('gpt-6-astra')
                    catalog_paths = [json.loads(arg.split('=', 1)[1]) for arg in catalog_args
                                     if arg.startswith('model_catalog_json=')]
                    (home / 'config.toml').write_text(
                        'model = "gpt-6-astra"\nmodel_provider = "study_guard"\n'
                        'approval_policy = "never"\nproject_doc_max_bytes = 0\n'
                        '[model_providers.study_guard]\nname = "OpenAI"\n'
                        'base_url = "http://127.0.0.1:1"\nwire_api = "responses"\n'
                        'supports_websockets = false\nrequest_max_retries = 0\nstream_max_retries = 0\n'
                        f'[mcp_servers.pyrualean]\nurl = {json.dumps(mcp_url)}\n'
                        '[features]\nmemories = false\nshell_snapshot = false\napps = false\nplugins = false\n'
                    )
                    if Path(frozen_cli).name == 'isolated_codex.py':
                        (home / 'isolation.json').write_text(json.dumps({
                            'cwd': str(workspace), 'read_only': catalog_paths, 'writable': [str(workspace)],
                        }))
                    transform = {'tools': ('mcp__pyrualean', {'python', 'finish'})} if tools_only else None
                    adapter = PlayAdapter(upstream=upstream_url, home=home, out=out / 'episode',
                                          mock=True, transform=transform)
                    adapter.closure = closure
                    with adapter.stack:
                        child = adapter.spawn(
                            [frozen_cli, 'exec', *catalog_args, '--skip-git-repo-check', '--json', '--sandbox',
                             'read-only', 'Call the python MCP tool once and read the returned result.'],
                            env={'PATH': os.environ['PATH'], 'HOME': str(home), 'CODEX_HOME': str(home)},
                            cwd=workspace, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                        )
                        reported = complete_probe(child, closure, remote, out, expected, frozen_cli=True)
                else:
                    with ResponseGuard(closure, upstream_url, mock=True, hold_timeout=90) as guard:
                        with subprocess.Popen([sys.executable, '-c', PLANNER, guard.url, mcp_url],
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                              text=True, start_new_session=True) as child:
                            reported = complete_probe(child, closure, remote, out, expected)
                expected_count = 2 if expected == 'running' else 1
                assert len(reached_upstream) == expected_count
                assert reported['success'] == (expected == 'success')
                assert reported['truncated'] == (expected == 'truncated')
                assert reported['terminated'] == (expected == 'success')
                return {'case': expected, 'reported': reported, 'upstream': len(reached_upstream),
                        'phase': closure.gate.phase.name, 'events': events}
            finally:
                mcp.should_exit = True
                worker.join(timeout=5)
                upstream.shutdown()
                mock.join(timeout=5)


def complete_probe(child, closure, remote, out, expected, *, frozen_cli=False):
    try:
        # Drain events while the planner runs. A long tool result can fill a
        # pipe, so read stdout concurrently with the shutdown handshake.
        if frozen_cli:
            captured = {}
            def drain(name, stream):
                captured[name] = stream.read()
            readers = [Thread(target=drain, args=(name, getattr(child, name)), daemon=True)
                       for name in ('stdout', 'stderr')]
            for reader in readers:
                reader.start()
            child.wait(timeout=230)
            for reader in readers:
                reader.join(timeout=5)
            stdout, stderr = captured['stdout'], captured['stderr']
        else:
            if expected != 'running':
                error = []
                def stop():
                    try:
                        closure.wait_and_stop(child, 230)
                    except Exception as exc:
                        error.append(exc)
                        if child.poll() is None:
                            child.kill()
                stopper = Thread(target=stop, daemon=True)
                stopper.start()
            stdout, stderr = child.communicate(timeout=235)
            if expected != 'running':
                stopper.join(timeout=5)
                if stopper.is_alive() or error:
                    raise RuntimeError('Planner terminal handshake failed') from (error[0] if error else None)
        (out / 'planner-events.jsonl').write_text(stdout)
        (out / 'planner-stderr.log').write_text(stderr)
        if expected != 'running':
            def close_host():
                try:
                    return remote.result()
                finally:
                    remote.close()
            closure.finish(close_host, lambda result: (out / 'official.json').write_text(
                json.dumps(result, indent=2) + '\n'))
        elif child.returncode or closure.gate.phase is not Phase.RUNNING:
            raise RuntimeError(f'Nonterminal path failed: {stderr}')
        if not frozen_cli:
            return json.loads(stdout.splitlines()[0])
        rows = [json.loads(line) for line in stdout.splitlines() if line.startswith('{')]
        for row in rows:
            item = row.get('item', {})
            result = item.get('result') or {}
            if row.get('type') == 'item.completed' and item.get('tool') == 'python':
                return json.loads(result['content'][0]['text'])
        raise RuntimeError('Frozen CLI omitted the MCP result')
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--success-fixture', type=Path)
    parser.add_argument('--frozen-cli', type=Path)
    parser.add_argument('--tools-only', action='store_true')
    args = parser.parse_args()
    if not args.server.startswith('http://127.0.0.1:'):
        parser.error('Run on a separately owned loopback server')
    if args.tools_only and not args.frozen_cli:
        parser.error('Tool layout verification requires the frozen CLI')
    args.output.mkdir(exist_ok=False)
    base = dict(suite='libero_spatial', task_id=8, seed=142, init_state_id=0, variant='BASE')
    cases = [(1, [[0] * 7], 'truncated', base), (2, [[0] * 7], 'running', base)]
    if args.success_fixture:
        fixture = json.loads(args.success_fixture.read_text())
        cases.append((fixture['max_steps'], fixture['actions'], 'success', fixture['spec']))
    for steps, actions, expected, spec in cases:
        target = args.output / expected
        target.mkdir()
        result = run_case(args.server, target, steps=steps, actions=actions, expected=expected, spec=spec,
                          frozen_cli=str(args.frozen_cli.resolve()) if args.frozen_cli else None,
                          tools_only=args.tools_only)
        (target / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
