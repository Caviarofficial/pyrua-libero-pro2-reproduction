"""Study-only Pi0.5 service with an explicit between-episode RNG reset.

This is evaluation infrastructure, not a policy improvement. It must replace
the existing service only between cohorts, after a recorded protocol amendment.
Resetting RNG does not make different observation/action histories identical.
"""
import argparse
import hashlib
import json
import random
import time

import numpy as np
import torch

from rpent.robots.components.pi05_vla_server import Pi05VLAFacade
from rpent.utils.config import get_pi05_checkpoint_path


class SeededPi05Facade(Pi05VLAFacade):
    def __init__(self, **kwargs):
        self._study_predictions = 0
        self._study_seed = None
        super().__init__(**kwargs)

    def _register_rpc(self):
        super()._register_rpc()
        # RpcFacade serializes this and predict with its existing write lock.
        self._rpc['study.reset_rng'] = self.reset_rng

    def reset_rng(self, seed):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('Study seed must be an integer in [0, 2**32)')
        previous_predictions = self._study_predictions
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
        self._study_predictions = 0
        self._study_seed = seed
        receipt = {
            'seed': seed, 'previous_predictions': previous_predictions,
            'predictions_since_reset': 0,
            'cpu_rng_sha256': hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            'cuda_rng_sha256': [hashlib.sha256(s.cpu().numpy().tobytes()).hexdigest()
                                for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
            'timestamp_unix': time.time(),
            'scope': 'Python, NumPy and Torch default RNG; no recurrent session-state claim',
        }
        print(json.dumps({'study_rng_reset': receipt}), flush=True)
        return receipt

    def predict(self, obs, options=None):
        if self._study_seed is None:
            raise RuntimeError('Study service requires reset_rng before first inference')
        result = super().predict(obs, options)
        self._study_predictions += 1
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=19785)
    parser.add_argument('--model-path', default=None)
    args = parser.parse_args()
    checkpoint = args.model_path or get_pi05_checkpoint_path()
    if not checkpoint:
        raise SystemExit('Missing Pi0.5 checkpoint')
    facade = SeededPi05Facade(model_path=checkpoint, embodiment='libero')
    facade.serve(transport='http', host='127.0.0.1', port=args.port, parent_watch=False)


if __name__ == '__main__':
    main()
