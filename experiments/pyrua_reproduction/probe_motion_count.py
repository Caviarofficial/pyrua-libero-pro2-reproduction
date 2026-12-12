"""Check whether upstream move_to.steps_used is an executed-action counter."""
import json

import numpy as np

from robots.libero.tools import LiberoPrimitives


class NoMotionEnvironment:
    terminated = False
    truncated = False

    def step(self, action):
        raise AssertionError('Already-at-target probe must not execute an action')


primitive = LiberoPrimitives(NoMotionEnvironment(), None, None, lambda: None)
primitive.set_obs({'states': np.zeros(8, dtype=np.float32)})
result = primitive.move_to([0.0, 0.0, 0.0])
assert result['steps_used'] == 1
assert primitive.recorded_frame_count() == 0
print(json.dumps({'kind': 'controlled_already_at_target_probe',
                  'returned_result': result, 'executed_actions': 0,
                  'interpretation': 'steps_used counts a terminal distance check as an iteration. Do not sum it as exact physical actions.',
                  'ownership': 'Upstream RPent primitive inherited by both A and B; not a PyRUA-only defect.'}, indent=2))
