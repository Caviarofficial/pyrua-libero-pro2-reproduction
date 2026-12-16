import unittest

from .accounting import Usage
from .budget import CostEnvelope
from .closure import EpisodeClosure
from .terminal import TerminalReceipt


class CostEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.budget = CostEnvelope(250, 150)
        self.closure = EpisodeClosure('ep', 'session', self.events.append, cost=self.budget)

    def test_concurrent_reservation_and_released_balance(self):
        self.assertEqual(self.closure.admission(), 1)
        self.assertEqual(self.closure.admission(), 'cost_budget')
        self.closure.transport_finished(1, ok=True, usage=Usage(5, 0, 1))
        self.assertEqual(self.closure.admission(), 2)
        self.closure.transport_finished(2, ok=True, usage=Usage(5, 0, 1))
        self.assertEqual(self.budget.known, 200)
        self.assertEqual(self.closure.admission(), 'cost_budget')

    def test_missing_usage_fails_closed_then_terminal_still_not_forwarded(self):
        self.assertEqual(self.closure.admission(), 1)
        self.closure.transport_finished(1, ok=True)
        self.assertEqual(self.closure.admission(), 'cost_budget')
        active = self.closure.tool_started()
        receipt = TerminalReceipt('ep', 'session', 'req', 2, True, False, True)
        self.assertTrue(self.closure.observation(receipt, expected_request='req'))
        self.closure.tool_finished(active, 'mcp', delivered=True)
        self.assertEqual(self.closure.admission(), 'terminal')
        self.assertEqual(self.budget.unknown, {1})

    def test_provider_usage_above_declared_ceiling_stops_further_calls(self):
        self.assertEqual(self.closure.admission(), 1)
        self.closure.transport_finished(1, ok=True, usage=Usage(20, 0, 0))
        self.assertTrue(self.budget.invalid)
        self.assertEqual(self.closure.admission(), 'cost_budget')
        self.assertEqual(self.events[0]['event'], 'cost_ceiling_exceeded')


if __name__ == '__main__':
    unittest.main()
