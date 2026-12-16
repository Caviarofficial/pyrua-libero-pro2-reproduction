"""One-step no-model smoke through frozen play, the real robot facade and CLI."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread
import time

from .play_adapter import PlayAdapter
from .runner import episode_args, episode_settings, get_slot
from .wire import decode


def run(server, out, codex, *, inspect_prefix=False, prefix_proof=None, task=8, shadow_prefetch=False, parallel_terminal=False, vision_fallback=False, preserve_finish=False):
    out.mkdir(exist_ok=False)
    row = get_slot(f'held36/libero_spatial/{task}/142/0/BASE')
    # Deliberately shorten the official limit for this transport smoke only.
    row['max_steps'] = '2' if vision_fallback else '1'
    shadow_prefetch = shadow_prefetch or vision_fallback
    (out / 'fixture-slot.json').write_text(json.dumps(row, indent=2) + '\n')
    os.environ.update(episode_settings(row))
    os.environ['PYRUA_PRO2_URL'] = server
    home = out / 'cli-home'
    private = out / 'private'
    for directory in (home, private):
        directory.mkdir(mode=0o700)
    (home / 'config.toml').write_text(
        'model = "gpt-6-astra"\nmodel_provider = "study_guard"\n'
        'approval_policy = "never"\nproject_doc_max_bytes = 0\n'
        'model_reasoning_effort = "high"\nmodel_auto_compact_token_limit = 945000\n'
        '[model_providers.study_guard]\nname = "OpenAI"\n'
        'base_url = "http://127.0.0.1:1"\nwire_api = "responses"\n'
        'supports_websockets = false\nrequest_max_retries = 0\nstream_max_retries = 0\n'
        '[features]\nmemories = false\nshell_snapshot = false\napps = false\nplugins = false\n'
    )
    episode = out / 'episode'
    workspace = episode / 'workspace'
    from pyrualean.play import codex_catalog_flags

    catalog = [json.loads(flag.split('=', 1)[1]) for flag in codex_catalog_flags('gpt-6-astra')
               if flag.startswith('model_catalog_json=')]
    (home / 'isolation.json').write_text(json.dumps({
        'cwd': str(workspace), 'read_only': catalog, 'writable': [str(private), str(workspace)],
    }))
    counters = []
    synchronous = []

    class ScriptedModel(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request = decode(self.rfile.read(int(self.headers['Content-Length'])),
                             self.headers.get('Content-Encoding', 'identity'))
            counters.append(len(request.get('tools', [])))
            index = len(counters)
            if index > (3 if preserve_finish else 1):
                self.send_error(500, 'Unexpected upstream request')
                return
            namespace = next(tool['name'] for tool in request['tools']
                             if tool.get('type') == 'namespace' and
                             any(f.get('name') == 'python' for f in tool.get('tools', [])))
            if inspect_prefix or prefix_proof:
                history = request['input']
                static_guide = (episode / 'prompt.txt').read_text().split('# Task card', 1)[0]
                heads = []
                for message in history:
                    if message.get('role') != 'developer':
                        break
                    heads.append(message['content'])
                prompt_index = next((i for i, item in enumerate(history)
                                     if any(isinstance(part, dict) and
                                            static_guide in part.get('text', '')
                                            for part in item.get('content', []))), None)
                def digest(part):
                    return hashlib.sha256(json.dumps(part, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                sequence = [digest(message) for message in heads]
                (out / 'prefix-proof.json').write_text(json.dumps({
                    'developer_contents': sequence, 'developer_messages': len(heads),
                    'guide_sha256': digest(static_guide), 'guide_index': prompt_index,
                    'guide_standalone': prompt_index is not None and any(
                        part.get('text') == static_guide for part in history[prompt_index]['content']),
                    'image_digests': [digest(part) for item in history for part in item.get('content', [])
                                      if isinstance(part, dict) and part.get('type') == 'input_image'],
                    'original_images': sum(part.get('type') == 'input_image' for item in history
                                           for part in item.get('content', []) if isinstance(part, dict)),
                    'matching_virtual_paths': all(
                        '/tmp/pyrua-v3-session' in json.dumps(head) for head in heads
                    ),
                }, indent=2) + '\n')
            code = 'print(robo.set_gripper(-1.0, steps=1))'
            if shadow_prefetch:
                code = 'print(robo.segment("bowl"))\n' + code
                if vision_fallback:
                    code += ('\nprint(robo.segment("bowl", step=0))'
                             '\nprint(robo.segment("bowl"))'
                             '\nprint(robo.set_gripper(-1.0, steps=1))')
                time.sleep(.15)  # Controlled mock planning window for the test.
            arguments = json.dumps({'code': code})
            item = {'id': 'fc_1', 'type': 'function_call', 'call_id': 'call_1', 'name': 'python',
                    'namespace': namespace, 'arguments': arguments, 'status': 'completed'}
            if index == 2:
                item.update(id='fc_2', call_id='call_2', name='finish', arguments=json.dumps(
                    {'status': 'failure', 'summary': 'Fixture reached the official step limit.'}))
            if index == 3:
                item = {'id': 'msg_3', 'type': 'message', 'role': 'assistant', 'status': 'completed',
                        'content': [{'type': 'output_text', 'text': 'Fixture finished.', 'annotations': []}]}
            response = {'id': f'resp_{index}', 'object': 'response', 'created_at': 1, 'status': 'completed',
                        'output': [item], 'usage': {'input_tokens': 10, 'output_tokens': 5,
                        'total_tokens': 15, 'input_tokens_details': {'cached_tokens': 0},
                        'output_tokens_details': {'reasoning_tokens': 0}}}
            if parallel_terminal:
                response['output'].append({**item, 'id': 'fc_2', 'call_id': 'call_2'})
            events = [{'type': 'response.created',
                       'response': {**response, 'status': 'in_progress', 'output': []}}]
            for output_index, call in enumerate(response['output']):
                if call['type'] == 'message':
                    events.extend([
                        {'type': 'response.output_item.added', 'output_index': output_index,
                         'item': {**call, 'content': [], 'status': 'in_progress'}},
                        {'type': 'response.output_text.delta', 'item_id': call['id'],
                         'output_index': output_index, 'content_index': 0, 'delta': call['content'][0]['text']},
                        {'type': 'response.output_item.done', 'output_index': output_index, 'item': call},
                    ])
                    continue
                events.extend([
                    {'type': 'response.output_item.added', 'output_index': output_index,
                     'item': {**call, 'arguments': '', 'status': 'in_progress'}},
                    {'type': 'response.function_call_arguments.delta', 'item_id': call['id'],
                     'output_index': output_index, 'delta': call['arguments']},
                    {'type': 'response.output_item.done', 'output_index': output_index, 'item': call},
                ])
            events.append({'type': 'response.completed', 'response': response})
            body = ''.join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                           for event in events).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    from rpent.robots.components.sam3_server import _encode_mask_png
    import numpy as np

    mask = np.zeros((1024, 1024), dtype=bool)
    mask[500:520, 500:520] = True
    fake_mask = {'found': True, 'score': .9, 'box': [.48, .48, .51, .51],
                 'mask_shape': [1024, 1024], 'mask_png_base64': _encode_mask_png(mask)}

    class ScriptedSam(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path != '/call' or payload.get('method') != 'sam3.segment':
                self.send_error(400)
                return
            image = base64.b64decode(payload['kwargs']['image_base64'])
            synchronous.append(hashlib.sha256(image).hexdigest())
            body = json.dumps({'ok': True, 'result': fake_mask}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with (ThreadingHTTPServer(('127.0.0.1', 0), ScriptedModel) as model,
          ThreadingHTTPServer(('127.0.0.1', 0), ScriptedSam) as sam):
        worker = Thread(target=model.serve_forever, daemon=True)
        worker.start()
        sam_worker = Thread(target=sam.serve_forever, daemon=True)
        sam_worker.start()
        def transform(folder):
            if not prefix_proof:
                return {}
            attestation = json.loads(prefix_proof.read_text())
            return {'guide': (folder / 'prompt.txt').read_text().split('# Task card', 1)[0],
                    'expected_developer': attestation['developer_contents'],
                    'stable_developer_prefix': True}
        def mock_vision(toolkit, env, record, stack):
            from copy import deepcopy
            from rpent.robots.components.sam3_client import Sam3Client
            from .vision import VisionPrefetch
            from .vision_pro2 import bind_prefetch

            def encode(image):
                digest = hashlib.sha256(image).hexdigest()
                record({'event': 'fixture_prefetch_png', 'sha256': digest})
                return {'digest': digest}

            def decode(state, **query):
                record({'event': 'fixture_decode_png', 'sha256': state['digest']})
                return fake_mask if vision_fallback else {'found': False, 'reason': 'deterministic test response'}

            prefetch = VisionPrefetch(encode, decode, None, record,
                                       resource_available=lambda: True, clone_state=deepcopy)
            stack.callback(prefetch.close)
            return bind_prefetch(toolkit, env, prefetch, record,
                                 decode_result=Sam3Client._decode_result,
                                 model='fixture-no-weights', precision='bytes')

        adapter = PlayAdapter(upstream=f'http://127.0.0.1:{model.server_port}',
                              home=home, out=episode, mock=True, transform=transform,
                              terminal_enabled=not preserve_finish,
                              vision_factory=mock_vision if shadow_prefetch else None)
        sam_url = f'http://127.0.0.1:{sam.server_port}' if vision_fallback else 'http://127.0.0.1:1'
        args = episode_args(row, episode, home, codex, 'http://127.0.0.1:1', sam_url)
        args[args.index('--budget-s') + 1] = '50'
        try:
            code = adapter.run(args)
        finally:
            model.shutdown()
            worker.join(timeout=5)
            sam.shutdown()
            sam_worker.join(timeout=5)
    result = json.loads((episode / 'result.json').read_text())
    if preserve_finish:
        if code != 0 or len(counters) != 3 or result['tool_turns'] != 2 or (
                episode / 'v3-close.json').exists():
            raise RuntimeError('Frozen finish fixture did not complete python, finish, and final response')
        return
    if not (episode / 'v3-close.json').is_file():
        raise RuntimeError(f'Frozen fixture failed: {result["status"]} {result.get("error")}')
    closure = json.loads((episode / 'v3-close.json').read_text())
    if code != 0 or len(counters) != 1 or result['tool_turns'] != 1:
        raise RuntimeError('Frozen play did not execute and close one tool call')
    if not closure['official']['truncated'] or closure['official']['step_count'] != int(row['max_steps']):
        raise RuntimeError('Expected the exact official fixture cutoff')
    if parallel_terminal:
        evidence = [json.loads(line) for line in (out / 'requests.jsonl').read_text().splitlines()]
        assert sum(row['event'] == 'terminal_tool_denied' for row in evidence) == 1
    if shadow_prefetch:
        wire = [json.loads(line) for line in (out / 'requests.jsonl').read_text().splitlines()]
        matched = [row for row in wire if row['event'] == 'prefetch_used']
        if len(matched) != 1:
            raise RuntimeError('Expected exactly one exact-image prefetched result')
        calls = [json.loads(line) for line in (episode / 'calls.jsonl').read_text().splitlines()]
        segments = [row for row in calls if row['tool'] == 'segment']
        if len(segments) != (3 if vision_fallback else 1) or not all(c['ok'] for c in segments):
            raise RuntimeError('Original segmentation tool did not accept the prefetched result')
        if vision_fallback:
            encoded = next(e['sha256'] for e in wire if e['event'] == 'fixture_prefetch_png')
            if len(synchronous) != 2 or synchronous[0] != encoded or synchronous[1] == encoded:
                raise RuntimeError('Wrong same-frame and current-frame synchronous fallback sequence')
            positions = [c['summary']['world_xyz'] for c in segments]
            if not positions[0] or positions[0] != positions[1] or not positions[2]:
                raise RuntimeError('Old-frame fallback changed the official back projection')
            (out / 'vision-fallback.json').write_text(json.dumps({
                'prefetch_hits': 1, 'sync_calls': 2, 'initial_and_explicit_history_png': encoded,
                'current_png': synchronous[1], 'projected_world_xyz': positions, 'model_weights_loaded': False,
            }, indent=2) + '\n')
    print(json.dumps({'official': closure['official'], 'upstream': len(counters),
                      'planner_exit': result['codex_returncode'], 'model': 'scripted-local'}))


def run_finish_pair(server, out, codex, task):
    out.mkdir(exist_ok=False)
    summaries = {}
    for name in ('native', 'automatic'):
        directory = out / name
        run(server, directory, codex, task=task, preserve_finish=name == 'native')
        episode = directory / 'episode'
        events = [json.loads(line) for line in (episode / 'pro2-events.jsonl').read_text().splitlines()]
        reset, = (row for row in events if row['event'] == 'observation' and row['step'] == 0)
        terminal, = (row for row in events if row['event'] == 'official_outcome')
        fields = ('status', 'success', 'terminated', 'truncated', 'reward', 'step_count', 'action_chain_hash')
        official = {key: terminal[key] for key in fields}
        result = json.loads((episode / 'result.json').read_text())
        wire = [json.loads(line) for line in (directory / 'requests.jsonl').read_text().splitlines()]
        summaries[name] = {
            'reset': reset['reproducibility']['initial_state_fingerprint'],
            'official': official,
            'planner_exit': result['codex_returncode'],
            'tool_turns': result['tool_turns'],
            'requests': sum(row['event'] == 'request_admitted' for row in wire),
        }
    native, automatic = summaries['native'], summaries['automatic']
    if native['reset'] != automatic['reset'] or native['official'] != automatic['official']:
        raise RuntimeError('Different official reset or terminal action chain in the finish pair')
    if (native['requests'], automatic['requests']) != (3, 1):
        raise RuntimeError('Unexpected request counts in the finish pair')
    (out / 'finish-pair.json').write_text(json.dumps({
        'provider': 'scripted-loopback', 'formal_episodes': 0,
        'same_transport_guard': True, 'saved_upstream_requests_in_fixture': 2, **summaries,
    }, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--codex', type=Path, required=True)
    parser.add_argument('--inspect-prefix', action='store_true')
    parser.add_argument('--shadow-prefetch', action='store_true')
    parser.add_argument('--parallel-terminal', action='store_true')
    parser.add_argument('--vision-fallback', action='store_true')
    parser.add_argument('--finish-pair', action='store_true')
    parser.add_argument('--prefix-proof', type=Path)
    parser.add_argument('--task', type=int, choices=[0, 8], default=8)
    args = parser.parse_args()
    if not args.server.startswith('http://127.0.0.1:'):
        parser.error('Use the isolated official fixture server')
    if args.finish_pair:
        run_finish_pair(args.server, args.output.resolve(), args.codex.resolve(), args.task)
        return
    run(args.server, args.output.resolve(), args.codex.resolve(), inspect_prefix=args.inspect_prefix,
        prefix_proof=args.prefix_proof.resolve() if args.prefix_proof else None, task=args.task,
        shadow_prefetch=args.shadow_prefetch, parallel_terminal=args.parallel_terminal, vision_fallback=args.vision_fallback)


if __name__ == '__main__':
    main()
