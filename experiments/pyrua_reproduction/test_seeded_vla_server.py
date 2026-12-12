"""Exercise actual RNG reset through the same RPC dispatch used by the study."""
import random
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from seeded_vla_server import SeededPi05Facade
from rpent.robots.components.vla_facade_base import BaseVLAFacade
from rpent.utils.rpc.http_rpc import HttpRpcServer


def facade_without_weights():
    facade = SeededPi05Facade.__new__(SeededPi05Facade)
    facade._study_predictions = 19
    facade._study_seed = None
    BaseVLAFacade.__init__(facade)
    return facade


def draws():
    result = [random.random(), np.random.normal(size=32), torch.randn(32)]
    if torch.cuda.is_available():
        result.append(torch.randn(32, device='cuda').cpu())
    return result


def test_rpc_reset_restores_rng_after_intervening_sampling():
    facade = facade_without_weights()
    first = facade._dispatch('study.reset_rng', (12345,), {})
    original = draws()
    draws()
    second = facade._dispatch('study.reset_rng', (12345,), {})
    repeated = draws()
    assert original[0] == repeated[0]
    np.testing.assert_array_equal(original[1], repeated[1])
    for left, right in zip(original[2:], repeated[2:]):
        assert torch.equal(left, right)
    assert first['cpu_rng_sha256'] == second['cpu_rng_sha256']
    assert first['cuda_rng_sha256'] == second['cuda_rng_sha256']
    assert first['previous_predictions'] == 19
    assert second['previous_predictions'] == 0
    facade._dispatch('study.reset_rng', (54321,), {})
    changed = draws()
    assert not torch.equal(original[2], changed[2])


@pytest.mark.parametrize('seed', [True, -1, 2**32, '123'])
def test_rejects_invalid_seed_without_mutating_rng(seed):
    facade = facade_without_weights()
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        facade._dispatch('study.reset_rng', (seed,), {})
    assert torch.equal(before, torch.get_rng_state())


def test_inference_without_reset_fails_before_loading_or_calling_model():
    facade = facade_without_weights()
    with pytest.raises(RuntimeError, match='requires reset_rng'):
        facade.predict({})


@pytest.mark.parametrize('reset_works', [True, False])
def test_qualification_cli_over_http_with_synthetic_model(tmp_path, reset_works):
    # This tests transport/serialization/receipt plumbing, not model quality.
    class SyntheticModel:
        def predict_action_batch(self, obs, mode):
            return torch.randn(1, 5, 7) + float(np.asarray(obs['states']).mean()), None

    facade = facade_without_weights()
    facade._model = SyntheticModel()
    if not reset_works:
        facade._study_seed = 0
        facade._rpc['study.reset_rng'] = lambda seed: {'seed': seed, 'synthetic_broken_reset': True}
    server = HttpRpcServer(('127.0.0.1', 0), facade._dispatch)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    observation = tmp_path / 'observation'
    observation.mkdir()
    np.savez_compressed(observation / 'observation.npz',
                        main_images=np.zeros((16, 16, 3), dtype=np.uint8),
                        wrist_images=np.zeros((16, 16, 3), dtype=np.uint8),
                        states=np.arange(8, dtype=np.float32))
    (observation / 'observation.json').write_text(json.dumps({'task_descriptions': 'transport test'}))
    output = tmp_path / 'qualification'
    try:
        run = subprocess.run([sys.executable, str(Path(__file__).with_name('qualify_seeded_vla.py')),
                              '--observation', str(observation),
                              '--endpoint', f'http://127.0.0.1:{server.server_address[1]}',
                              '--out', str(output)], capture_output=True, text=True, timeout=45)
        report = json.loads((output / 'qualification.json').read_text())
        if not reset_works:
            assert run.returncode != 0
            assert not report['same_seed_equal_at_1e_6']
            return
        assert run.returncode == 0, run.stdout + run.stderr
        assert report['same_seed_bitwise_equal']
        assert report['different_seed_max_abs_delta'] > 0
        assert report['environment_actions'] == 0
        with np.load(output / 'actions.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(data['first'], data['repeated'])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
