import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .ablation import analyze
from .batch import digest, prepare
from .report import paired_interval, summarize_exit, task_sensitivity
from .score import request_metrics
from .selection import load_selection, verify_pilot
from .wire_evidence import request_summary


class ReportingTests(unittest.TestCase):
    def test_wire_audit_uses_digests_without_request_body(self):
        payload = {
            'model': 'fixture',
            'instructions': 'do not persist this instruction',
            'prompt_cache_key': 'private cache key',
            'input': [
                {'type': 'message', 'role': 'developer',
                 'content': [{'type': 'input_text', 'text': '/private/workspace'}]},
                {'type': 'message', 'role': 'user',
                 'content': [{'type': 'input_text', 'text': 'shared guide'},
                             {'type': 'input_image', 'image_url': 'data:image/png;base64,secret'}]},
                {'type': 'function_call', 'call_id': 'unique call identifier'},
                {'type': 'function_call_output', 'call_id': 'unique call identifier'},
            ],
        }
        result = request_summary(payload, guide='shared guide')
        self.assertEqual(result['guide_positions'], [[1, 0, True]])
        self.assertEqual(result['image_positions'][0][:2], [1, 1])
        self.assertEqual(result['tool_call_chain'][0][1], result['tool_call_chain'][1][1])
        encoded = json.dumps(result)
        for private in ('do not persist', '/private/workspace', 'shared guide', 'base64,secret',
                        'unique call identifier', 'private cache key'):
            self.assertNotIn(private, encoded)

    def test_missing_cached_tool_attribution_is_unknown(self):
        ledger = [
            {'event': 'request_admitted', 'index': 1, 'model': 'fixture', 'tools_sha256': 'hash'},
            {'event': 'response_completed', 'index': 1, 'model': 'fixture-version',
             'usage': {'input_tokens': 10, 'output_tokens': 2,
                       'input_tokens_details': {'cached_tokens': 0}}},
        ]
        first, = request_metrics(ledger)
        self.assertTrue(first['first'])
        self.assertEqual(first['cached_tokens'], 0)
        self.assertIsNone(first['tools_input_tokens'])
        self.assertEqual(first['model_returned'], 'fixture-version')

    def test_factorial_interaction_uses_only_complete_quartets(self):
        def arm(cost, success=True):
            return {'microdollars': cost, 'success': success, 'requests': 2}
        result = analyze({
            'slot-1': {'R': arm(100), 'T': arm(70), 'P': arm(90), 'TP': arm(55)},
            'slot-2': {'R': arm(120), 'T': arm(60, False)},
        }, ['slot-1', 'slot-2'])
        self.assertFalse(result['all_quartets_completed'])
        self.assertEqual(result['complete_quartets'], 1)
        self.assertEqual(result['interaction_microdollars_by_slot'], {'slot-1': -5})
        self.assertEqual(result['comparisons']['tool_without_prefix']['flips']['1→0'], 1)
        self.assertIsNone(result['comparisons']['tool_without_prefix']['first_request_cache_delta_tokens_observed'])

    def test_exit_report_uses_real_pairs_and_keeps_tail_separate(self):
        frozen = dict(success=True, terminal_kind='success', official_steps=4, requests=3,
                      microdollars=100, phases={'active_requests': 1, 'success_tail_requests': 2},
                      local_followup_denied=0)
        candidate = dict(frozen, requests=1, microdollars=60, phases={'active_requests': 1},
                         local_followup_denied=1)
        result = summarize_exit({'slot-1': {'F': frozen, 'R': candidate}, 'slot-2': {'R': candidate}},
                                {'slot-1': {}, 'slot-2': {}})
        self.assertEqual(result['complete_pairs'], 1)
        self.assertEqual(result['scored_arms_by_slot']['slot-2'], ['R'])
        self.assertFalse(result['all_pairs_completed'])
        self.assertEqual(result['F']['requests'], 3)
        self.assertEqual(result['R']['requests'], 1)
        self.assertEqual(result['paired_slots'][0]['F']['phases']['success_tail_requests'], 2)
        self.assertEqual(result['paired_slots'][0]['R']['local_followup_denied'], 1)

    def test_confirmation_exclusions_keep_whole_tasks_with_suite_keys(self):
        success = dict(success=True, microdollars=100, requests=2)
        failure = dict(success=False, microdollars=50, requests=1)
        rows = [('A', '0', success, failure), ('A', '0', success, failure),
                ('B', '0', success, success), ('B', '1', success, success)]
        result = task_sensitivity(rows, {('A', '0'), ('B', '1')}, [('A', '0')])
        excluding_a, excluding_b0, _ = result['leave_one_task_out']
        self.assertEqual(excluding_a['pairs'], 2)
        self.assertEqual(excluding_a['success_delta'], 0)
        self.assertEqual(excluding_b0['flips']['1→0'], 2)
        self.assertEqual(result['exclude_registered_pilot_tasks']['pairs'], 1)
        self.assertEqual(result['exclude_attempted_pilot_tasks']['pairs'], 2)

    def test_zero_baseline_cost_does_not_hide_call_interval(self):
        frozen = dict(success=True, microdollars=0, requests=2)
        candidate = dict(success=True, microdollars=10, requests=1)
        checked = paired_interval([('suite', '1', frozen, candidate)], draws=11)
        self.assertEqual(checked['zero_success_draws'], 0)
        self.assertEqual(checked['undefined_cost_draws'], 11)
        self.assertIsNone(checked['cost_ratio_upper_95'])
        self.assertEqual(checked['call_ratio_upper_95'], .5)

    def test_reduced_pilot_screen_and_selection_lock(self):
        manifest = prepare('ablation', arms=('R', 'T'))
        self.assertEqual(manifest['planned_episodes'], 16)
        self.assertEqual(sum(row['arm'] == 'R' for row in manifest['jobs'][::2]), 4)
        planned = {row['slot']['slot'] for row in manifest['jobs']}
        frozen = dict(success=True, microdollars=100, requests=3,
                      phases={'active_requests': 2, 'active_microdollars': 80})
        candidate = dict(success=True, microdollars=70, requests=2,
                         phases={'active_requests': 2, 'active_microdollars': 70})
        report = {'stage': 'ablation', 'runtime_locked': True, 'factorial_comparisons': analyze(
            {slot: {'R': frozen, 'T': candidate} for slot in planned}, planned, manifest['arms'])}
        screen = report['factorial_comparisons']['candidate_screen']['T']
        self.assertTrue(screen['total_cost_reduction_at_least_5_percent'])
        self.assertTrue(screen['active_cost_decreased'])
        verify_pilot('T', report)
        with self.assertRaisesRegex(ValueError, 'complete registered'):
            verify_pilot('P', report)
        with self.assertRaisesRegex(ValueError, 'runtime-locked'):
            verify_pilot('T', {**report, 'runtime_locked': False})
        with TemporaryDirectory() as tmp:
            pilot = Path(tmp) / 'pilot.json'
            pilot.write_text(json.dumps(report))
            selection = Path(tmp) / 'selection.json'
            selection.write_text(json.dumps({'arm': 'T', 'pilot_report': str(pilot),
                                             'pilot_report_sha256': digest(pilot), 'decision_note': 'Test review'}))
            self.assertEqual(load_selection(selection)['arm'], 'T')
            pilot.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'changed'):
                load_selection(selection)


if __name__ == '__main__':
    unittest.main()
