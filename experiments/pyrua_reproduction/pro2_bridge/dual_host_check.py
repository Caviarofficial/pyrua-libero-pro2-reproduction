"""Exercise the frozen host and HTTP contract with no policy or planner."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rlinf.envs.libero.utils import get_libero_image, get_libero_wrist_image, quat2axisangle
from rpent.memory import MemoryManager

from .client import LiberoEnv
from .dynamic_1024 import AuditedRemote
from .host import build_robot
from .sensor import CAMERAS, back_project, camera_frame


def check(url, seed, scratch):
    spec = dict(suite='libero_10', task_id=8, variant='BASE', seed=seed, init_state_id=seed - 142,
                control_mode='relative', max_steps=520, camera_height=1024, camera_width=1024)
    remote = AuditedRemote(url)
    env = LiberoEnv(remote, native_policy_inputs=True, **spec)
    toolkit = None
    try:
        memory = MemoryManager(root=scratch / 'memory', memory_access='read_only')
        robot, toolkit = build_robot(env, scratch / 'artifacts', memory=memory)
        obs = env.observation
        info = remote.reply
        initial = info['environment_reproducibility']['initial_state_fingerprint']
        assert [g['satisfied'] for g in info['goal_predicate_progress']] == [False, False, True]
        policy = env.policy_observation()
        assert np.array_equal(policy['main_images'], get_libero_image({'agentview_image': obs['agentview_policy_image']}))
        assert np.array_equal(policy['wrist_images'], get_libero_wrist_image({
            'robot0_eye_in_hand_image': obs['robot0_eye_in_hand_policy_image']}))
        quat = obs['robot0_eef_quat_xyzw'].copy()
        for sign in (1, -1):
            obs['robot0_eef_quat_xyzw'] = sign * quat
            expected = quat2axisangle((sign * quat).copy()).astype(np.float32)
            assert np.array_equal(env.policy_observation()['states'][3:6], expected)
        obs['robot0_eef_quat_xyzw'] = quat
        samples = {}
        for camera in CAMERAS:
            rgb, _, _ = camera_frame(obs, camera)
            assert rgb.shape == (1024, 1024, 3) and np.array_equal(robot.image(camera), rgb)
            lo, _, _ = camera_frame(obs, camera, policy=True)
            low_render, low_depth = env.render_camera(CAMERAS[camera], 256, 256, depth=True)
            assert np.array_equal(low_render[::-1], lo) and low_depth.shape[:2] == (256, 256)
            expected = back_project(obs, camera, 512, 512)
            measured = robot.back_project(512, 512, camera=camera).world_xyz
            samples[camera] = float(np.max(np.abs(expected - measured)))
            assert samples[camera] <= .005
        env.step([0, 0, 0, 0, 0, 0, -1])
        assert [g['satisfied'] for g in remote.reply['info']['goal_predicate_progress']] == [False, False, True]
        return {'passed': True, 'fingerprint': initial, 'max_error_m': max(samples.values())}
    finally:
        if toolkit is not None:
            toolkit.close()
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = {}
    for seed in (142, 143):
        with TemporaryDirectory(prefix='pyrua-dual-host-') as directory:
            report[seed] = check(args.url, seed, Path(directory))
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
