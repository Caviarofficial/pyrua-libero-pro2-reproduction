from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import unittest
import urllib.error
import urllib.request

from .closure import EpisodeClosure
from .guard import ResponseGuard
from .terminal import Phase


class GuardTests(unittest.TestCase):
    def test_429_and_incomplete_stream_keep_their_real_evidence(self):
        observed = []
        closure = EpisodeClosure('episode', 'session', observed.append)
        upstream_seen = []

        class FaultModel(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                upstream_seen.append(self.path)
                if len(upstream_seen) == 1:
                    self.send_error(429, 'Test overload')
                    return
                body = b'data: {"type":"response.created"}\n\n'
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with ThreadingHTTPServer(('127.0.0.1', 0), FaultModel) as backend:
            worker = Thread(target=backend.serve_forever, daemon=True)
            worker.start()
            try:
                with ResponseGuard(closure, f'http://127.0.0.1:{backend.server_port}', mock=True) as guard:
                    request = urllib.request.Request(guard.url, data=b'{}')
                    with self.assertRaises(urllib.error.HTTPError) as first:
                        urllib.request.urlopen(request, timeout=2)
                    self.assertEqual(first.exception.code, 429)
                    first.exception.close()
                    with urllib.request.urlopen(request, timeout=2) as second:
                        self.assertIn(b'response.created', second.read())
            finally:
                backend.shutdown()
                worker.join(timeout=2)
        self.assertEqual(len(upstream_seen), 2)
        self.assertEqual(closure.transport_errors, [1, 2])
        self.assertIs(closure.gate.phase, Phase.RUNNING)
        self.assertFalse(any(row['event'] == 'response_completed' for row in observed))
        self.assertEqual({row['index'] for row in observed if row['event'] == 'stream_closed'}, {1, 2})

    def test_attested_prefix_cannot_apply_to_different_developer_message(self):
        from .wire import rewrite
        raw = json.dumps({'input': [{'role': 'developer', 'content': [{'type': 'input_text', 'text': 'new'}]},
                                   {'role': 'user', 'content': [{'type': 'input_text', 'text': 'guide task'}]}]}).encode()
        result = rewrite(raw, 'identity', guide='guide ', stable_developer_prefix=True,
                         expected_developer=['unexpected'])
        self.assertEqual(result, (raw, 'identity', 'unsupported'))


if __name__ == '__main__':
    unittest.main()
