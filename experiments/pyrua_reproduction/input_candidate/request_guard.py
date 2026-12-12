"""Per-episode Responses gate. No request bodies or credentials are persisted."""
from __future__ import annotations
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HOP = {'host', 'connection', 'transfer-encoding', 'content-length', 'accept-encoding', 'upgrade', 'proxy-authorization', 'proxy-connection'}

from .transform import transform_request

class RequestGuard:
    def __init__(self, upstream: str, limit: int, ledger: Path, *, common_prompt: str, mock=False):
        parsed = urlsplit(upstream)
        if limit < 1 or (not mock and (parsed.scheme != 'https' or parsed.hostname not in {'chatgpt.com', 'api.openai.com'})):
            raise ValueError('Invalid upstream or limit')
        if mock and parsed.hostname not in {'127.0.0.1', 'localhost'}:
            raise ValueError('Mock upstream must be loopback')
        self.common_prompt = common_prompt
        self.upstream = upstream.rstrip('/')
        self.limit, self.ledger = limit, ledger
        self.lock = threading.Lock()
        self.forwarded = self.denied = 0
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        if self.ledger.exists():
            raise FileExistsError(self.ledger)
        guard = self
        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def log_message(self, *_):
                pass
            def do_GET(self):
                self.reply(405, {'error': {'message': 'Only Responses POST is permitted'}})
            def reply(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            def do_POST(self):
                if urlsplit(self.path).path != '/responses' or self.headers.get('Transfer-Encoding'):
                    self.reply(400, {'error': {'message': 'Unexpected path or transfer encoding'}})
                    return
                data = self.rfile.read(int(self.headers.get('Content-Length', '0')))
                try:
                    encoding = self.headers.get('Content-Encoding', 'identity')
                    if encoding == 'zstd':
                        import zstandard
                        with zstandard.ZstdDecompressor().stream_reader(__import__('io').BytesIO(data)) as reader:
                            decoded = reader.read()
                    elif encoding == 'gzip':
                        import gzip
                        decoded = gzip.decompress(data)
                    elif encoding == 'identity':
                        decoded = data
                    else:
                        raise ValueError('Unsupported request encoding')
                    payload = json.loads(decoded)
                    capture_dir = guard.ledger.parent / 'wire-requests'
                    capture_dir.mkdir(mode=0o700, exist_ok=True)
                    import gzip as capture_gzip
                    capture_path = capture_dir / ('%03d.json.gz' % (guard.forwarded + 1))
                    with capture_gzip.open(capture_path, 'wb') as capture_stream:
                        capture_stream.write(decoded)
                    capture_path.chmod(0o600)
                    payload, rewrite_audit = transform_request(payload, guard.common_prompt)
                    data = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode()
                    with capture_gzip.open(capture_dir / ('%03d.sent.json.gz' % (guard.forwarded + 1)), 'wb') as capture_stream:
                        capture_stream.write(data)
                    (capture_dir / ('%03d.sent.json.gz' % (guard.forwarded + 1))).chmod(0o600)
                except (ValueError, UnicodeError):
                    self.reply(400, {'error': {'message': 'Invalid JSON'}})
                    return
                with guard.lock:
                    if guard.forwarded >= guard.limit:
                        guard.denied += 1
                        guard.record({'event': 'budget_denied', 'forwarded': guard.forwarded})
                        self.reply(400, {'error': {'type': 'invalid_request_error', 'code': 'study_call_budget_exhausted', 'message': 'study_call_budget_exhausted'}})
                        return
                    guard.forwarded += 1
                    index = guard.forwarded
                    guard.record({'event': 'request_admitted', 'index': index,
                                  'request_sha256': hashlib.sha256(data).hexdigest(),
                                  'rewrite': rewrite_audit, 'bytes': len(data), 'model': payload.get('model'),
                                  'reasoning': payload.get('reasoning'),
                                  'tool_types': sorted({t.get('type', '') for t in payload.get('tools', [])}),
                                  'tool_names': [t.get('name') for t in payload.get('tools', [])],
                                  'tools_sha256': hashlib.sha256(json.dumps(payload.get('tools'), sort_keys=True).encode()).hexdigest(),
                                  'instructions_sha256': hashlib.sha256(str(payload.get('instructions', '')).encode()).hexdigest(),
                                  'parallel_tool_calls': payload.get('parallel_tool_calls'),
                                  'input_types': [t.get('type') for t in payload.get('input', [])] if isinstance(payload.get('input'), list) else []})
                headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != 'content-encoding'}
                headers['Accept-Encoding'] = 'identity'
                req = urllib.request.Request(guard.upstream + '/responses', data=data, headers=headers, method='POST')
                try:
                    # Disable redirects to keep account credentials on the selected host.
                    class NoRedirect(urllib.request.HTTPRedirectHandler):
                        def redirect_request(self, *_args, **_kwargs):
                            return None
                    opener = urllib.request.build_opener(NoRedirect)
                    # No additional transport deadline: the pinned CLI and episode
                    # watchdog own timeouts. A shorter proxy timeout changes runs.
                    phase = 'connect_or_response_headers'
                    with opener.open(req) as response:
                        phase = 'response_stream'
                        guard.record({'event': 'upstream_status', 'index': index, 'status': response.status})
                        self.send_response(response.status)
                        for k, v in response.headers.items():
                            if k.lower() not in HOP:
                                self.send_header(k, v)
                        self.send_header('Connection', 'close')
                        self.end_headers()
                        # read1 forwards incremental SSE without waiting for EOF.
                        buffer = b''
                        while chunk := response.read1(65536):
                            buffer += chunk
                            while b'\n' in buffer:
                                line, buffer = buffer.split(b'\n', 1)
                                if line.startswith(b'data: '):
                                    try:
                                        event = json.loads(line[6:])
                                    except ValueError:
                                        continue
                                    if event.get('type') == 'response.completed':
                                        receipt = event.get('response', {})
                                        guard.record({'event': 'response_completed', 'index': index, 'response_id': receipt.get('id'), 'model': receipt.get('model'), 'usage': receipt.get('usage')})
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        self.close_connection = True
                        guard.record({'event': 'stream_closed', 'index': index})
                except urllib.error.HTTPError as exc:
                    guard.record({'event': 'upstream_error', 'index': index, 'status': exc.code})
                    # Never persist an upstream body: it may echo request data.
                    self.reply(exc.code, {'error': {'message': f'Upstream HTTP {exc.code}'}})
                except Exception as exc:
                    reason = getattr(exc, 'reason', exc)
                    # Never log exception strings, URLs, headers or request bodies.
                    guard.record({'event': 'transport_error', 'index': index,
                                  'phase': phase, 'exception_type': type(exc).__name__,
                                  'cause_type': type(reason).__name__,
                                  'errno': getattr(reason, 'errno', None),
                                  'ssl_library': getattr(reason, 'library', None) if isinstance(reason, ssl.SSLError) else None,
                                  'ssl_reason': getattr(reason, 'reason', None) if isinstance(reason, ssl.SSLError) else None})
                    self.close_connection = True
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
    @property
    def url(self):
        return f'http://127.0.0.1:{self.server.server_port}'
    def record(self, row):
        with self.ledger.open('a') as stream:
            stream.write(json.dumps({'time_unix': time.time(), **row}) + '\n')
    def start(self):
        self.thread.start()
        return self.url
    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
