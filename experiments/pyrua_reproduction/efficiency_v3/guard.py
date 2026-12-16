"""Candidate Responses guard. Admission and stream completion share the episode coordinator."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
from time import perf_counter_ns
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .accounting import Usage
from .wire import decode, rewrite
from .wire_evidence import body_digest, request_summary


HOP_HEADERS = {
    'host', 'connection', 'transfer-encoding', 'content-length', 'accept-encoding',
    'upgrade', 'proxy-authorization', 'proxy-connection', 'keep-alive', 'te', 'trailer',
}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class ResponseGuard:
    def __init__(self, closure, upstream, *, mock=False, transform=None,
                 max_body=32 * 1024 * 1024, hold_timeout=15, before_forward=None):
        parsed = urlsplit(upstream)
        valid = parsed.hostname == '127.0.0.1' and parsed.scheme == 'http' if mock else (
            parsed.hostname in {'chatgpt.com', 'api.openai.com'} and parsed.scheme == 'https'
        )
        if not valid or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('Unsupported Responses upstream')
        guard = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *_args):
                pass

            def error_reply(self, status, code):
                body = json.dumps({'error': {'code': code}}).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.error_reply(405, 'method_not_allowed')

            def do_POST(self):
                self.close_connection = True
                if self.path != '/responses' or self.headers.get('Transfer-Encoding'):
                    return self.error_reply(400, 'unsupported_transport')
                try:
                    length = int(self.headers.get('Content-Length', '-1'))
                except ValueError:
                    return self.error_reply(400, 'invalid_length')
                if not 0 <= length <= max_body:
                    return self.error_reply(413, 'invalid_length')
                data = self.rfile.read(length)
                if len(data) != length:
                    return
                index = closure.admission()
                if index == 'terminal':
                    closure.wait_for_disconnect(hold_timeout)
                    return
                if not isinstance(index, int):
                    return self.error_reply(400, f'candidate_{index}')
                completed = False
                metered = None
                response_id = None
                try:
                    if before_forward is not None:
                        before_forward(index)
                    declared = self.headers.get('Content-Encoding', 'identity')
                    body, encoding, disposition = rewrite(data, declared, **(transform or {}))
                    audit_started = perf_counter_ns()
                    admission = {'event': 'request_admitted', 'index': index, 'bytes': len(body),
                                 'transform': disposition, 'wire_sha256': body_digest(body)}
                    try:
                        admission.update(request_summary(
                            decode(body, encoding), guide=(transform or {}).get('guide'),
                        ))
                    except (ValueError, TypeError, KeyError, AttributeError, ImportError, OSError):
                        admission['shape'] = 'unavailable'
                    admission['wire_audit_ns'] = perf_counter_ns() - audit_started
                    closure.record(admission)
                    headers = {key: value for key, value in self.headers.items()
                               if key.lower() not in HOP_HEADERS | {'content-encoding'}}
                    if encoding != 'identity':
                        headers['Content-Encoding'] = encoding
                    headers['Accept-Encoding'] = 'identity'
                    request = urllib.request.Request(upstream.rstrip('/') + '/responses',
                                                     data=body, headers=headers, method='POST')
                    with urllib.request.build_opener(NoRedirect).open(request) as response:
                        closure.record({'event': 'upstream_status', 'index': index, 'status': response.status})
                        self.send_response(response.status)
                        for key, value in response.headers.items():
                            if key.lower() not in HOP_HEADERS:
                                self.send_header(key, value)
                        self.send_header('Connection', 'close')
                        self.end_headers()
                        for line in response:
                            if line.startswith(b'data: '):
                                try:
                                    event = json.loads(line[6:])
                                except ValueError:
                                    event = {}
                                if isinstance(event, dict) and event.get('type') == 'response.completed':
                                    item = event['response']
                                    if response_id is not None and response_id != item['id']:
                                        raise ValueError('Multiple response IDs on one request')
                                    response_id = item['id']
                                    if item.get('usage'):
                                        current = Usage.from_receipt(item['usage'])
                                        if metered is not None and metered != current:
                                            raise ValueError('Conflicting usage on one request')
                                        metered = current
                                    closure.record({'event': 'response_completed', 'index': index,
                                                    'response_id': response_id, 'model': item.get('model'),
                                                    'usage': item.get('usage')})
                                    completed = True
                            self.wfile.write(line)
                            self.wfile.flush()
                except urllib.error.HTTPError as exc:
                    closure.record({'event': 'upstream_error', 'index': index, 'status': exc.code})
                    self.error_reply(exc.code, 'upstream_error')
                except (OSError, ValueError, KeyError) as exc:
                    completed = False
                    closure.record({'event': 'transport_error', 'index': index,
                                    'exception_type': type(exc).__name__})
                finally:
                    closure.transport_finished(index, ok=completed, usage=metered)
                    closure.record({'event': 'stream_closed', 'index': index, 'complete': completed})

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.url = f'http://127.0.0.1:{self.server.server_port}/responses'

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
