from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from .batch import digest, prepare
from .supervisor import Supervisor, load_grant, validate_manifest


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.driver = Supervisor(python='/bin/python', baseline_cli='/frozen/codex', prefix_cli='/p/codex',
                                 prefix_proof=None, ceiling=200, selection='T')

    def test_baseline_and_candidate_commands_stay_separate(self):
        manifest = prepare('exit')
        command_f = self.driver.command(manifest['jobs'][0], Path('/tmp/v3-exit-f'))
        command_r = self.driver.command(manifest['jobs'][1], Path('/tmp/v3-exit-r'))
        self.assertIn('experiments.pyrua_reproduction.pro2_bridge.model_runtime', command_f)
        self.assertIn('B', command_f)
        self.assertNotIn('--authorized-run', command_f)
        self.assertIn('experiments.pyrua_reproduction.efficiency_v3.runner', command_r)
        self.assertIn('R', command_r)
        self.assertIn('/frozen/codex', command_r)
        self.assertEqual(self.driver.effective_arm('K'), 'T')

    def test_grant_locks_the_plan_blocks_and_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = root / 'batch'
            manifest_path = root / 'plan.json'
            permit = root / 'authorization.json'
            manifest_path.write_text(json.dumps(prepare('exit')))
            manifest = validate_manifest(manifest_path)
            grant = {'plan_sha256': digest(manifest_path), 'stage': 'exit', 'batch_root': str(batch),
                     'allow_real_provider': True, 'allow_model_weights': True, 'blocks': [1],
                     'max_attempts': 4, 'request_limit': 160, 'microdollar_limit': 32000,
                     'per_request_ceiling_microdollars': 200}
            permit.write_text(json.dumps(grant))
            self.assertEqual(load_grant(permit, manifest_path, manifest, batch), grant)
            with self.assertRaisesRegex(ValueError, 'exact batch'):
                load_grant(permit, manifest_path, manifest, root / 'different')
            grant['blocks'] = [3]
            permit.write_text(json.dumps(grant))
            with self.assertRaisesRegex(ValueError, 'registered blocks'):
                load_grant(permit, manifest_path, manifest, batch)
            manifest['jobs'][0]['slot']['max_steps'] = '1'
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'registered schedule'):
                validate_manifest(manifest_path)


if __name__ == '__main__':
    unittest.main()
