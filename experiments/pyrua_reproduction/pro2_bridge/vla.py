"""Constrain Pi0.5 outputs at the new Pro2.0 controller boundary."""
import numpy as np
from rpent.robots.components.pi05_vla_client import Pi05VLAClient


def bound_vla_actions(actions, schema):
    chunk = np.asarray(actions, dtype=np.float32)
    if chunk.ndim != 2 or chunk.shape[1] != 7 or not len(chunk) or not np.isfinite(chunk).all():
        raise ValueError('Pi0.5 must return a nonempty finite [chunk, 7] array')
    if schema.get('control_mode') != 'relative' or list(schema.get('shape', [])) != [7]:
        raise ValueError('Expected official relative seven-dimensional controller')
    lower, upper = np.asarray(schema['low']), np.asarray(schema['high'])
    if lower.shape != (7,) or upper.shape != (7,) or not (
            np.isfinite(lower).all() and np.isfinite(upper).all() and (lower < upper).all()):
        raise ValueError('Invalid controller action bounds')
    bounded = np.ascontiguousarray(np.clip(chunk, lower, upper), dtype=np.float32)
    return bounded, {
        'chunk_length': len(chunk), 'clipped_components': int(np.count_nonzero(chunk != bounded)),
        'max_correction': float(np.max(np.abs(chunk - bounded))),
        'raw_min': chunk.min(axis=0).tolist(), 'raw_max': chunk.max(axis=0).tolist(),
    }


class Pro2Pi05Client(Pi05VLAClient):
    def __init__(self, rpc_client, remote, record):
        super().__init__(rpc_client, embodiment='libero')
        self.remote, self.record = remote, record

    def predict(self, env_obs, options=None):
        raw = super().predict(env_obs, options)
        bounded, audit = bound_vla_actions(raw, self.remote.action_schema)
        self.record({'event': 'vla_action_bounds', 'step': self.remote.next_step_index, **audit})
        return bounded
