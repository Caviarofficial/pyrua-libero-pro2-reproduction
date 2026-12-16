import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .sam_worker import validate_parity_proof


class SamProofTests(unittest.TestCase):
    def test_real_factory_checks_model_identity_and_both_query_types(self):
        with TemporaryDirectory() as root, patch.dict(os.environ, {'RPENT_SAM3_DEVICE': 'cpu'}):
            root = Path(root)
            checkpoint = root / 'weights'
            checkpoint.write_bytes(b'fixture')
            proof = root / 'proof.json'
            evidence = {
                'passed': True, 'device': 'cpu', 'checkpoint_sha256': hashlib.sha256(b'fixture').hexdigest(),
                'checks': [{'query': 'text_prompt', 'equal': True}, {'query': 'point', 'equal': True}],
            }
            proof.write_text(json.dumps(evidence))
            self.assertEqual(validate_parity_proof(proof, checkpoint), evidence)
            checkpoint.write_bytes(b'other')
            with self.assertRaisesRegex(ValueError, 'checkpoint and device'):
                validate_parity_proof(proof, checkpoint)
            checkpoint.write_bytes(b'fixture')
            evidence['checks'].pop()
            proof.write_text(json.dumps(evidence))
            with self.assertRaisesRegex(ValueError, 'checkpoint and device'):
                validate_parity_proof(proof, checkpoint)


if __name__ == '__main__':
    unittest.main()

class VisionPerformanceTests(unittest.TestCase):
    def test_equal_masks_do_not_make_a_prefetch_miss_eligible(self):
        from .sam_worker import performance_evidence

        proof = {
            'checks': [{'sequence': 0, 'query': 'text_prompt', 'baseline_cache_warm': False,
                        'sync_s': 19.9, 'equal': True}],
            'controlled_overlap': {'same_result': True, 'simulated_planner_window_s': 6,
                                   'launch_to_query_result_s': 28.39,
                                   'ready_at_query': False, 'sync_fallback': True},
        }
        result = performance_evidence(proof)
        self.assertFalse(result['eligible'])
        self.assertEqual(result['reason'], 'prefetch_not_ready')
        self.assertAlmostEqual(result['candidate_minus_baseline_s'], 2.49)

    def test_eligible_only_if_completed_prefetch_improves_matched_timing(self):
        from .sam_worker import performance_evidence

        proof = {
            'checks': [{'sequence': 0, 'query': 'text_prompt', 'baseline_cache_warm': False,
                        'sync_s': 20., 'equal': True}],
            'controlled_overlap': {'same_result': True, 'simulated_planner_window_s': 7.,
                                   'launch_to_query_result_s': 9.,
                                   'ready_at_query': True, 'sync_fallback': False},
        }
        self.assertTrue(performance_evidence(proof)['eligible'])
        proof['controlled_overlap']['launch_to_query_result_s'] = 27.
        self.assertEqual(performance_evidence(proof)['reason'], 'no_measured_overlap_benefit')
        proof['controlled_overlap']['launch_to_query_result_s'] = float('nan')
        self.assertEqual(performance_evidence(proof)['reason'], 'missing_matched_timing')
