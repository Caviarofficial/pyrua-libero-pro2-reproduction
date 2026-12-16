import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .batch import BatchJournal, prepare
from .report import timing_distributions
from .review import pairing_findings, review_batch
from .score import time_intervals


class ReviewTests(unittest.TestCase):
    def test_reverse_order_uses_named_control_and_preserves_turnover(self):
        result = pairing_findings('exit', [
            {'block': 2, 'arm': 'R', 'slot': 'slot', 'success': False},
            {'block': 2, 'arm': 'F', 'slot': 'slot', 'success': True},
            {'block': 1, 'arm': 'R', 'slot': 'other', 'success': True},
            {'block': 1, 'arm': 'F', 'slot': 'other', 'success': False},
        ])
        finding, = result
        self.assertEqual(finding['block'], 2)
        self.assertEqual(finding['control']['arm'], 'F')

    def test_regression_blocks_resume_and_archives_step_evidence(self):
        with TemporaryDirectory() as tmp:
            journal = BatchJournal(Path(tmp), prepare('exit'), max_attempts=4,
                                   request_limit=160, microdollar_limit=500000)
            with journal.locked():
                for index, (job, success) in enumerate([('0001-F', True), ('0002-R', False)]):
                    folder = journal.root / job / 'attempt-001.accepted/run/episode'
                    folder.mkdir(parents=True)
                    evidence = [
                        {'event': 'primitive_start', 'step': 0, 'name': 'move',
                         'arguments': {'target': index}},
                        {'event': 'observation', 'step': 0, 'images': {'camera': 'same'}},
                        {'event': 'observation', 'step': 1, 'images': {'camera': str(index)}},
                        {'event': 'official_outcome', 'step_count': 1, 'success': success,
                         'status': 'terminated' if success else 'truncated'},
                    ]
                    (folder / 'pro2-events.jsonl').write_text(
                        ''.join(json.dumps(line) + '\n' for line in evidence))
                path, = review_batch(journal, block=1)
                frozen = json.loads(path.read_text())
                self.assertEqual(frozen['first_differences']['first_different_primitive']['position'], 1)
                self.assertEqual(frozen['first_differences']['first_different_official_observation']['step'], 1)
            with journal.locked():
                self.assertEqual(review_batch(journal), [path])
                self.assertEqual(review_batch(journal, [frozen['review_digest']]), [])
                self.assertEqual(journal.next_job(), '0003-R')

    def test_time_denominators_and_missing_terminal_remain_visible(self):
        metrics = time_intervals(
            [{'time_unix': 10}, {'time_unix': 12}, {'time_unix': 15, 'terminated': True}],
            {'time_unix': 16}, {'total_wall_s': 8},
        )
        self.assertEqual(metrics['reset_to_first_action_receipt_s'], 2)
        self.assertEqual(metrics['reset_to_official_terminal_s'], 5)
        self.assertEqual(metrics['terminal_to_official_outcome_fetch_s'], 1)
        self.assertIsNone(time_intervals([{'time_unix': 10}], {}, {})['reset_to_official_terminal_s'])
        report = timing_distributions({'F': {'total_wall_s': [10, 20, 40]}})
        self.assertEqual(report['F']['total_wall_s'], {'n': 3, 'p50_s': 20, 'p95_s': 40})


if __name__ == '__main__':
    unittest.main()
