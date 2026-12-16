"""Test the shutdown handshake across socket, ASGI and subprocess boundaries."""
import asyncio
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .closure import EpisodeClosure
from .mcp_delivery import watch_tool_delivery
from .terminal import Phase, TerminalReceipt


class ClosureIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.closure = EpisodeClosure('ep', 'session', self.events.append)
        self.receipt = TerminalReceipt('ep', 'session', 'step-rpc', 7, True, False, True)
        self.official = {'episode_id': 'ep', 'session_id': 'session',
                         'last_request_id': 'step-rpc', 'step_count': 7,
                         'terminated': True, 'truncated': False, 'success': True}

    def deliver(self, *, rpc_id=16, drop_last=False, rpc_method='tools/call', result=True, terminal=False):
        request = json.dumps({'jsonrpc': '2.0', 'id': rpc_id, 'method': rpc_method}).encode()
        body = {'jsonrpc': '2.0', 'id': rpc_id, 'result' if result else 'error': {}}
        delivered = []

        async def app(scope, receive, send):
            self.assertEqual((await receive())['body'], request)
            if terminal:
                self.assertTrue(self.closure.observation(self.receipt, expected_request='step-rpc'))
            await send({'type': 'http.response.start', 'status': 200, 'headers': []})
            await send({'type': 'http.response.body', 'body': json.dumps(body).encode(),
                        'more_body': drop_last})

        async def receive():
            return {'type': 'http.request', 'body': request, 'more_body': False}

        async def send(message):
            delivered.append(message)

        asyncio.run(watch_tool_delivery(app, self.closure)(
            {'type': 'http', 'method': 'POST'}, receive, send,
        ))
        return delivered

    def test_tcp_pending_post_stays_local_and_owned_child_exits(self):
        forwarded = []
        closure = self.closure

        class GuardFixture(BaseHTTPRequestHandler):
            def do_POST(self):
                index = closure.admission()
                if index == 'terminal':
                    closure.wait_for_disconnect(5)
                    self.close_connection = True
                    return
                forwarded.append(index)
                self.send_response(200)
                self.send_header('Content-Length', '0')
                self.end_headers()
                self.wfile.flush()
                closure.transport_finished(index, ok=True)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(('127.0.0.1', 0), GuardFixture) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            # The synthetic planner first uses the guard normally and waits
            # until instructed by the test to submit its next request.
            source = """
import sys, urllib.request
url = sys.argv[1]
def call():
    return urllib.request.urlopen(urllib.request.Request(url, data=b'{}'), timeout=6)
with call() as reply:
    print(reply.status, flush=True)
if sys.stdin.readline():
    with call() as reply:
        print(reply.status, flush=True)
"""
            with tempfile.TemporaryDirectory() as folder:
                archive = Path(folder) / 'official.json'
                with subprocess.Popen(
                    [sys.executable, '-c', source, f'http://127.0.0.1:{server.server_port}'],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                ) as planner:
                    try:
                        self.assertEqual(planner.stdout.readline().strip(), '200')
                        self.deliver(terminal=True)
                        self.assertIs(closure.gate.phase, Phase.TOOL_FLUSHED)
                        planner.stdin.write('continue\n')
                        planner.stdin.flush()
                        self.assertLess(closure.wait_and_stop(planner, 5), 0)
                        closure.finish(lambda: self.official,
                                       lambda value: archive.write_text(json.dumps(value)))
                        self.assertEqual(json.loads(archive.read_text()), self.official)
                    finally:
                        if planner.poll() is None:
                            planner.kill()
                self.assertEqual(forwarded, [1])
            server.shutdown()
            thread.join(timeout=2)
        self.assertIs(closure.gate.phase, Phase.ARCHIVED)
        self.assertEqual([e['event'] for e in self.events],
                         ['terminal_latched', 'tool_flushed', 'post_terminal_request',
                          'planner_stopped', 'runtime_closed'])

    def test_incomplete_failed_or_unrelated_mcp_responses_do_not_flush(self):
        self.deliver(result=False)
        self.deliver(rpc_method='tools/list')
        self.assertIs(self.closure.gate.phase, Phase.RUNNING)
        self.deliver(drop_last=True, terminal=True)
        self.assertIs(self.closure.gate.phase, Phase.FAULT)

    def test_nonterminal_transport_failure_preserves_retry(self):
        index = self.closure.admission()
        self.closure.transport_finished(index, ok=False)
        self.assertEqual(self.closure.transport_errors, [1])
        self.assertIs(self.closure.gate.phase, Phase.RUNNING)
        self.assertEqual(self.closure.admission(), 2)

    def test_inflight_error_remains_fault(self):
        index = self.closure.admission()
        self.deliver(terminal=True)
        self.closure.transport_finished(index, ok=False)
        self.assertIs(self.closure.gate.phase, Phase.FAULT)


if __name__ == '__main__':
    unittest.main()
