"""Loopback-only transport verification, with synthetic responses and no model."""
import gzip
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import urllib.request
import urllib.error
from .request_guard import RequestGuard


def run():
    received = []

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            received.append((json.loads(body), self.headers.get('Content-Encoding')))
            data = b'data: {"type":"response.completed","response":{"id":"offline","usage":{}}}\n\n'
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Mock)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    common = 'Static offline prompt\n'
    tools = [{'type': 'namespace', 'name': 'mcp__pyrualean', 'description': 'offline',
              'tools': [{'type': 'function', 'name': name, 'parameters': {}} for name in ['python', 'finish']]}]
    payload = {'tools': tools, 'input': [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'dynamic /offline/path'}]},
        {'role': 'user', 'content': [{'type': 'input_text', 'text': common + '# Task card\noffline'}]}]}
    try:
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / 'receipts.jsonl'
            guard = RequestGuard(f'http://127.0.0.1:{server.server_port}', 2, ledger,
                                 common_prompt=common, mock=True)
            guard.start()
            try:
                for compressed in [False, True]:
                    data = json.dumps(payload).encode()
                    headers = {'Content-Type': 'application/json'}
                    if compressed:
                        data = gzip.compress(data)
                        headers['Content-Encoding'] = 'gzip'
                    request = urllib.request.Request(guard.url + '/responses', data=data, headers=headers)
                    with urllib.request.urlopen(request) as response:
                        assert b'response.completed' in response.read()
                try:
                    urllib.request.urlopen(urllib.request.Request(guard.url + '/responses', data=json.dumps(payload).encode()))
                except urllib.error.HTTPError as error:
                    assert error.code == 400
                else:
                    raise AssertionError('Budget gate did not reject third request')
            finally:
                guard.close()
            assert len(received) == 2
            assert all(encoding is None for _, encoding in received)
            assert all(body['input'][0]['content'][0]['text'] == common for body, _ in received)
            assert sum(json.loads(line)['event'] == 'response_completed' for line in ledger.read_text().splitlines()) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    print('PASS: identity/gzip, rebuilt length/encoding, streaming receipts, budget gate; loopback only')


if __name__ == '__main__':
    run()
