from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from .batch import BatchJournal, prepare
from .report import paired_interval, summarize_batch


def ledger(path, *, receipt=True):
    rows = [{'event': 'request_admitted', 'index': 1}]
    if receipt:
        rows.append({'event': 'response_completed', 'index': 1, 'response_id': 'demo',
                     'usage': {'input_tokens': 10, 'input_tokens_details': {'cached_tokens': 0},
                               'output_tokens': 1}})
    (path / 'requests.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


class BatchTests(unittest.TestCase):
    def journal(self, tmp, **limits):
        return BatchJournal(Path(tmp), prepare('exit'), **{
            'max_attempts': 5, 'request_limit': 8, 'microdollar_limit': 10000, **limits,
        })

    def test_materialized_orders_and_confirmation_size(self):
        self.assertEqual([row['arm'] for row in prepare('exit')['jobs']], ['F', 'R', 'R', 'F'])
        self.assertEqual(prepare('ablation')['planned_episodes'], 32)
        self.assertEqual(prepare('vision')['planned_episodes'], 16)
        self.assertEqual(prepare('confirm')['planned_episodes'], 264)

    def test_interruption_requires_resolution_and_charge_remains(self):
        with TemporaryDirectory() as tmp:
            journal = self.journal(tmp)
            identifier = journal.next_job()
            with journal.locked():
                attempt = journal.begin(identifier, reserve_requests=1, reserve_microdollars=1000)
                ledger(attempt)
            with journal.locked():
                with self.assertRaisesRegex(ValueError, 'interrupted'):
                    journal.begin(identifier, reserve_requests=1, reserve_microdollars=1000)
                journal.finalize(attempt, accepted=False, note='interrupted')
                retry = journal.begin(identifier, reserve_requests=1, reserve_microdollars=1000)
                ledger(retry)
                journal.finalize(retry, accepted=False, note='tool_error')
            report = summarize_batch(Path(tmp))
            self.assertEqual(report['arms']['F']['requests'], 2)
            self.assertEqual(report['arms']['F']['technical_microdollars'], 300)
            self.assertEqual(report['arms']['F']['technical_attempts'], 2)
            self.assertEqual(journal.next_job(), identifier)

    def test_unknown_usage_never_becomes_free_or_accepted(self):
        with TemporaryDirectory() as tmp:
            journal = self.journal(tmp)
            identifier = journal.next_job()
            with journal.locked():
                path = journal.begin(identifier, reserve_requests=1, reserve_microdollars=1000)
                ledger(path, receipt=False)
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    journal.finalize(path, accepted=True)
                journal.finalize(path, accepted=False, note='provider_receipt_missing')
                with self.assertRaisesRegex(ValueError, 'Unknown'):
                    journal.begin(identifier, reserve_requests=1, reserve_microdollars=1000)
                self.assertEqual(journal.totals().unknown, 1)

    def test_resume_rejects_changed_budget_and_out_of_order(self):
        with TemporaryDirectory() as tmp:
            journal = self.journal(tmp)
            with journal.locked():
                with self.assertRaisesRegex(ValueError, 'next registered'):
                    journal.begin('0002-R', reserve_requests=1, reserve_microdollars=1000)
            with self.assertRaisesRegex(ValueError, 'changed manifest or budget'):
                with self.journal(tmp, request_limit=100).locked():
                    self.fail('changed budget unexpectedly accepted')

    def test_runtime_evidence_survives_restart_and_rejects_drift(self):
        with TemporaryDirectory() as tmp:
            evidence = {'sources': {'candidate.py': 'frozen-candidate'}}
            with self.journal(tmp, runtime_evidence=evidence).locked():
                pass
            path = Path(tmp) / 'environment.json'
            self.assertEqual(json.loads(path.read_text()), evidence)
            path.unlink()
            with self.journal(tmp, runtime_evidence=evidence).locked():
                pass
            self.assertEqual(json.loads(path.read_text()), evidence)
            with self.assertRaisesRegex(ValueError, 'changed.*runtime'):
                with self.journal(tmp, runtime_evidence={'sources': {'candidate.py': 'changed'}}).locked():
                    self.fail('changed candidate source unexpectedly accepted')
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                with self.journal(tmp, runtime_evidence=evidence).locked():
                    self.fail('changed environment evidence unexpectedly accepted')

    def test_single_request_cost_violation_stops_next_attempt_even_under_total(self):
        with TemporaryDirectory() as tmp:
            journal = self.journal(tmp, runtime_evidence={'per_request_ceiling_microdollars': 100})
            with journal.locked():
                identifier = journal.next_job()
                attempt = journal.begin(identifier, reserve_requests=2, reserve_microdollars=200)
                ledger(attempt)  # One 150-microdollar request within the 200 total reservation.
                with self.assertRaisesRegex(ValueError, 'over-budget'):
                    journal.finalize(attempt, accepted=True)
                journal.finalize(attempt, accepted=False, note='request_above_ceiling')
                self.assertEqual(journal.totals().microdollars, 150)
                self.assertEqual(journal.totals().above_request_ceiling, 1)
                with self.assertRaisesRegex(ValueError, 'exceeded the locked per-request'):
                    journal.begin(identifier, reserve_requests=2, reserve_microdollars=200)

    def test_bootstrap_reports_degenerate_success_interval(self):
        frozen = dict(success=True, microdollars=125, requests=2)
        candidate = dict(success=True, microdollars=100, requests=1)
        rows = [('suite1', 'task0', frozen, candidate), ('suite1', 'task1', frozen, candidate)]
        result = paired_interval(rows, draws=30)
        self.assertEqual(result['cost_ratio_upper_95'], .8)
        self.assertEqual(result['call_ratio_upper_95'], .5)
        self.assertTrue(result['success_interval_degenerate'])


if __name__ == '__main__':
    unittest.main()
