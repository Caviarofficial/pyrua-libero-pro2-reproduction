"""Capture a real simulator observation without issuing any VLA inference."""
import json
import os
from pathlib import Path

import numpy as np

from pyrualean.hosts.rpent_libero import Cell, boot

root = Path(os.environ['PYRUA_STUDY_ROOT'])
output = root / 'vla-rng-qualification-observation'
if output.exists():
    raise SystemExit('Observation output already exists; inspect rather than overwrite')
toolkit, daemons = boot(Cell('libero_object_swap', 2, 0, cuda_device=0), output,
                        rpent_root=os.environ['RPENT_ROOT'], env_only=True)
try:
    obs = toolkit.primitives._last_obs
    arrays = {key: np.asarray(obs[key]) for key in
              ['main_images', 'wrist_images', 'extra_view_images', 'states']
              if obs.get(key) is not None}
    np.savez_compressed(output / 'observation.npz', **arrays)
    metadata = {'suite': 'libero_object_swap', 'task': 2, 'seed': 0,
                'task_descriptions': str(obs['task_descriptions']),
                'arrays': {key: {'shape': list(value.shape), 'dtype': str(value.dtype)}
                           for key, value in arrays.items()},
                'purpose': 'Real VLA input for future RNG qualification only',
                'model_inference_calls': 0, 'policy_primitive_calls': 0,
                'environment_note': 'Independent simulator initialization/reset only; no active episode touched'}
    (output / 'observation.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata), flush=True)
finally:
    for daemon in reversed(daemons):
        daemon.stop()
