import asyncio
import json
import unittest

from .closure import EpisodeClosure
from .mcp_delivery import watch_tool_delivery
from .terminal import Phase, TerminalReceipt


class TerminalRaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_queued_tool_is_denied_after_first_action_terminates(self):
        events = []
        closure = EpisodeClosure('ep', 'session', events.append)
        first_entered = asyncio.Event()
        first_may_finish = asyncio.Event()
        second_waiting = asyncio.Event()
        delivered = {}
        executed = []

        async def native(scope, receive, send):
            data = json.loads((await receive())['body'])
            index = data['id']
            executed.append(index)
            if index == 1:
                first_entered.set()
                await first_may_finish.wait()
                terminal = TerminalReceipt('ep', 'session', 'req1', 3, True, False, True)
                self.assertTrue(closure.observation(terminal, expected_request='req1'))
            await send({'type': 'http.response.start', 'status': 200})
            await send({'type': 'http.response.body',
                        'body': json.dumps({'id': index, 'result': {}}).encode()})

        wrapped = watch_tool_delivery(native, closure)

        async def call(index):
            chunks = iter([b'{"jsonrpc":"2.0",', f'"method":"tools/call","id":{index}}}'.encode()])

            async def receive():
                payload = next(chunks)
                if index == 2:
                    second_waiting.set()
                return {'type': 'http.request', 'body': payload, 'more_body': payload.endswith(b',')}

            async def send(data):
                if data['type'] == 'http.response.body':
                    delivered[index] = json.loads(data['body'])

            return await wrapped({'type': 'http', 'method': 'POST'}, receive, send)

        first = asyncio.create_task(call(1))
        await asyncio.wait_for(first_entered.wait(), timeout=1)
        second = asyncio.create_task(call(2))
        await asyncio.wait_for(second_waiting.wait(), timeout=1)
        self.assertEqual(closure.waiting_tools, 2)
        first_may_finish.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=1)
        self.assertEqual(executed, [1])
        self.assertIn('result', delivered[1])
        self.assertEqual(delivered[2]['error']['code'], -32000)
        self.assertIs(closure.gate.phase, Phase.TOOL_FLUSHED)
        self.assertEqual(closure.admission(), 'terminal')
        self.assertTrue(closure.ready_to_stop())
        outcome = [e['event'] for e in events]
        self.assertNotIn('terminal_tool_ambiguous', outcome)
        self.assertIn('terminal_tool_denied', outcome)

    async def test_nonterminal_queue_preserves_serial_work(self):
        closure = EpisodeClosure('ep', 'session', lambda _: None)
        ran = []

        async def native(_scope, receive, send):
            index = json.loads((await receive())['body'])['id']
            ran.append(index)
            await asyncio.sleep(0)
            await send({'type': 'http.response.start', 'status': 200})
            await send({'type': 'http.response.body',
                        'body': json.dumps({'id': index, 'result': {}}).encode()})

        wrapped = watch_tool_delivery(native, closure)

        async def call(index):
            async def receive():
                return {'type': 'http.request',
                        'body': json.dumps({'method': 'tools/call', 'id': index}).encode()}

            async def send(_):
                pass

            await wrapped({'type': 'http', 'method': 'POST'}, receive, send)

        await asyncio.gather(call(1), call(2))
        self.assertEqual(ran, [1, 2])
        self.assertIs(closure.gate.phase, Phase.RUNNING)
        self.assertEqual(closure.waiting_tools, 0)


if __name__ == '__main__':
    unittest.main()
