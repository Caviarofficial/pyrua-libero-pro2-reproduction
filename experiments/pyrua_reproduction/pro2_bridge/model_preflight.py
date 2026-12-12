"""Real local SAM3/VLA and official server preflight. No planner requests."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from .model_play import boot
from .vla import bound_vla_actions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v2'))
from runtime import start_services, terminate


def main(output):
    output.mkdir(exist_ok=False)
    schema = {'control_mode': 'relative', 'shape': [7], 'low': [-1]*7, 'high': [1]*7}
    known, meta = bound_vla_actions([[1.02, -.02, 0, 0, 0, 0, -1.02]], schema)
    assert np.allclose(known, [[1, -.02, 0, 0, 0, 0, -1]]) and meta['clipped_components'] == 2
    for invalid in (np.ones((1,6)), [[np.nan]*7]):
        try:
            bound_vla_actions(invalid, schema)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid action shape/value was accepted')
    services, endpoints = start_services(output, os.environ.copy())
    checks = {}
    try:
        for case in ('BASE', 'D07', 'D10'):
            os.environ['PYRUA_PRO2_VARIANT'] = case
            folder = output / case
            folder.mkdir()
            toolkit, _ = boot(SimpleNamespace(suite='libero_spatial', task=0, seed=142),
                              folder, vla_endpoint=endpoints['vla'], sam3_endpoint=endpoints['sam3'])
            try:
                from pyrualean.hosts.common import RpentBackend
                from pyrualean.libero import LiberoRobot
                robot = LiberoRobot(RpentBackend(toolkit))
                assert robot.image('agentview', step=0).shape == (1024, 1024, 3)
                for camera in ('agentview', 'wrist'):
                    assert np.isfinite(robot.back_project(512, 512, camera=camera).world_xyz).all()
                segment = robot.segment(point=(512, 512))
                assert not segment.error, segment.error
                # Exercises original primitive prediction and chunk execution.
                robot.pi0_pick('pick up the black bowl between the plate and the ramekin', max_chunks=1)
                remote = toolkit.primitives.env.remote
                assert remote.next_step_index > 0
                assert remote.next_step_index <= 220
                rows = [json.loads(l) for l in (folder / 'pro2-events.jsonl').read_text().splitlines()]
                bounds = [r for r in rows if r['event'] == 'vla_action_bounds']
                assert bounds and len([r for r in rows if r['event']=='observation']) == remote.next_step_index+1
                checks[case] = {'accepted_steps': remote.next_step_index, 'sam3_found':segment.found,
                                'vla_action_bounds': bounds}
                print(case, checks[case], flush=True)
            finally:
                toolkit.close()
        (output / 'summary.json').write_text(json.dumps(checks, indent=2)+'\n')
    finally:
        for service in reversed(services):
            terminate(service)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
