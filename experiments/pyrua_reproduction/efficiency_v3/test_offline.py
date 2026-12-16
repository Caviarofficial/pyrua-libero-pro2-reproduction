import gzip
import json
import unittest

from .terminal import Phase, TerminalGate, TerminalReceipt
from .wire import rewrite


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.gate = TerminalGate('ep', 'session')
        self.done = TerminalReceipt('ep', 'session', 'request', 21, True, False, True)

    def test_inflight_finishes_before_closure(self):
        self.assertEqual(self.gate.admit(1), 'forward')
        self.assertTrue(self.gate.observe(self.done, expected_request='request'))
        self.assertEqual(self.gate.admit(2), 'terminal')
        self.assertFalse(self.gate.observe(self.done, expected_request='request'))
        self.gate.tool_flushed()
        with self.assertRaises(RuntimeError):
            self.gate.planner_stopped()
        self.gate.stream_closed(1)
        self.gate.planner_stopped()
        self.gate.host_closed()
        self.assertTrue(self.gate.verify_receipt(self.done))
        self.gate.archived()
        self.assertIs(self.gate.phase, Phase.ARCHIVED)

    def test_wrong_request_old_session_and_out_of_order(self):
        advanced = TerminalReceipt('ep', 'session', 'later', 22, False, False, False)
        stale = TerminalReceipt('ep', 'old', 'request', 21, True, False, True)
        self.assertFalse(self.gate.observe(advanced, expected_request='later'))
        self.assertFalse(self.gate.observe(self.done, expected_request='other'))
        self.assertFalse(self.gate.observe(stale, expected_request='request'))
        self.assertFalse(self.gate.observe(self.done, expected_request='request'))
        self.assertEqual(self.gate.admit(1), 'forward')

    def test_conflicting_official_result_faults(self):
        self.assertTrue(self.gate.observe(self.done, expected_request='request'))
        self.gate.tool_flushed()
        self.gate.planner_stopped()
        self.gate.host_closed()
        self.assertFalse(self.gate.verify_receipt(None))
        self.assertIs(self.gate.phase, Phase.FAULT)


class WireTests(unittest.TestCase):
    def setUp(self):
        self.payload = {
            'tools': [{'type': 'namespace', 'name': 'robot', 'tools': [
                {'name': 'python'}, {'name': 'finish'}, {'name': 'extra'}]}],
            'input': [
                {'role': 'developer', 'content': [{'type': 'input_text', 'text': 'fixed'}]},
                {'role': 'user', 'content': [
                    {'type': 'input_image', 'image_url': 'data:image/png;base64,AA=='},
                    {'type': 'input_text', 'text': 'guide task'}]},
                {'type': 'function_call', 'name': 'python', 'call_id': 'a'},
                {'type': 'function_call_output', 'call_id': 'a', 'output': 'result'},
            ],
        }
        self.options = {'tools': ('robot', {'python', 'finish'})}
        self.raw = gzip.compress(json.dumps(self.payload).encode())

    def test_independent_changes_and_idempotence(self):
        body, codec, status = rewrite(self.raw, 'gzip', **self.options)
        self.assertEqual((codec, status), ('identity', 'rewritten'))
        self.assertEqual(json.loads(body)['input'], self.payload['input'])
        options = {'guide': 'guide ', 'stable_developer_prefix': True}
        body, codec, status = rewrite(self.raw, 'gzip', **options)
        self.assertEqual(json.loads(body)['tools'], self.payload['tools'])
        self.assertEqual(json.loads(body)['input'][-2:], self.payload['input'][-2:])
        self.assertEqual(json.loads(body)['input'][2]['content'][0], self.payload['input'][1]['content'][0])
        self.assertEqual(rewrite(body, codec, **options), (body, codec, 'unchanged'))

    def test_unsupported_preserves_transport(self):
        self.assertEqual(rewrite(self.raw, 'gzip', guide='guide '), (self.raw, 'gzip', 'unsupported'))
        self.assertEqual(rewrite(self.raw, 'custom', **self.options), (self.raw, 'custom', 'unsupported'))
        self.assertEqual(rewrite(b'bad gzip', 'gzip', **self.options), (b'bad gzip', 'gzip', 'unsupported'))


if __name__ == '__main__':
    unittest.main()
