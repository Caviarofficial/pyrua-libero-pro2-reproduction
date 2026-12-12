"""Read original PyRUA tools against the local Pro2.0 worker with models disabled."""
import argparse
import json
from pathlib import Path

import numpy as np
from libero_remote import RemoteLiberoEnv
from rpent.memory import MemoryManager

from .client import LiberoEnv
from .host import build_robot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    remote = RemoteLiberoEnv(args.url, timeout=90)
    env = LiberoEnv(remote, suite='libero_spatial', task_id=0, seed=142,
                    init_state_id=0, variant='base', control_mode='relative',
                    camera_height=1024, camera_width=1024, max_steps=2)
    toolkit = None
    try:
        memory = MemoryManager(root=args.output / 'memory', memory_access='read_only')
        robot, toolkit = build_robot(env, args.output / 'artifacts', memory=memory)
        for camera in ('agentview', 'wrist'):
            assert robot.image(camera, step=0).shape[:2] == (1024, 1024)
            projection = robot.back_project(512, 512, camera=camera, step=0)
            assert projection.world_xyz is not None and np.isfinite(projection.world_xyz).all()
        assert 'goal_predicate_progress' not in env.raw_obs()
        _, _, _, trunc, _ = env.chunk_step([[0, 0, 0, 0, 0, 0, -1]] * 3)
        assert len(trunc) == 2 and bool(trunc[-1])
        outcome = remote.result()
        assert outcome['step_count'] == 2 and not robot.done
        (args.output / 'result.json').write_text(json.dumps(outcome, indent=2))
        print('PASS: frozen PyRUA images, both back-projections, stop on truncation')
    finally:
        if toolkit is not None:
            toolkit.close()
        env.close()


if __name__ == '__main__':
    main()
