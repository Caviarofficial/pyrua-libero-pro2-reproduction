"""Check that a static burner triangulates through the real RPent geometry API."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from robots.libero.tools import dump_state
from rpent.memory import MemoryManager

from .client import LiberoEnv
from .dynamic_1024 import AuditedRemote
from .host import build_robot
from .sensor import CAMERAS, back_project, camera_frame
from .shared_prefix import CASES, SPEC, TRIGGER

# Safe viewpoints above the table, with the gripper open throughout the replay.
VIEWPOINTS = ((-.12, -.15, 1.25), (-.15, -.19, 1.25), (-.08, -.22, 1.28))
CENTER_TOLERANCE = .008


def burner_pixels(rgb):
    rr, gg, bb = rgb.astype(np.float32).transpose(2, 0, 1)
    red = (rr > 130) & (rr > 1.32 * gg + 8) & (rr > 1.32 * bb + 8)
    kernel_size = 3 if rgb.shape[0] == 256 else 11
    expanded = cv2.dilate(red.astype(np.uint8), np.ones((kernel_size, kernel_size), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(expanded)
    ring = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    rows, cols = np.nonzero(red & (labels == ring))
    size = rgb.shape[0]
    assert len(rows) > size and .07 * size < np.ptp(cols) < .6 * size, (len(rows), size)
    assert rows.min() > 2 and rows.max() < size - 3
    assert cols.min() > 2 and cols.max() < size - 3
    return rows, cols


def fit_burner_center(points):
    # The projected pixel density depends on camera angle. Fit the outer
    # boundary in world XY so dense parts of the red rings do not move the center.
    outline = cv2.convexHull(points[:, :2].astype(np.float32)).reshape(-1, 2).astype(float)
    x, y = outline.T
    x_center, y_center, _ = np.linalg.lstsq(
        np.column_stack((2 * x, 2 * y, np.ones(len(x)))), x*x + y*y, rcond=None,
    )[0]
    radii = np.linalg.norm(outline - [x_center, y_center], axis=1)
    radius = np.median(radii)
    assert .04 < radius < .07
    assert np.max(np.abs(radii - radius)) < .012
    return [float(x_center), float(y_center), float(np.median(points[:, 2]))]


def project_burner(robot, obs, camera, size):
    low = size == 256
    resolution = 'low' if low else 'high'
    rgb, depth, meta = camera_frame(obs, camera, policy=low)
    assert np.array_equal(rgb, robot.image(camera, resolution=resolution))
    rows, cols = burner_pixels(rgb)
    points = robot.world_map(camera, resolution=resolution)[rows, cols].astype(float)
    assert np.isfinite(points).all() and np.ptp(points[:, 2]) < .015
    errors = []
    pixels = []
    row_mid, col_mid = rows.mean(), cols.mean()
    for r, c in [(row_mid, col_mid), (rows.max(), col_mid), (row_mid, cols.max())]:
        i = np.argmin((rows - r) ** 2 + (cols - c) ** 2)
        row, col = int(rows[i]), int(cols[i])
        host = robot.back_project(row, col, camera=camera, resolution=resolution)
        assert host.image_size == (size, size)
        error = np.max(np.abs(back_project(obs, camera, row, col, policy=low) - host.world_xyz))
        assert error < .002
        errors.append(float(error))
        pixels.append(dict(row=row, col=col, world_xyz=host.world_xyz))
    assert depth.shape == (size, size, 1)
    return dict(center_m=fit_burner_center(points), red_pixel_centroid_m=points.mean(axis=0).tolist(),
                red_pixels=len(rows), samples=pixels,
                frame=meta['frame_step'], camera_to_world=meta['extrinsic_cam2world'].tolist(),
                max_sdk_error_m=max(errors))


def capture(robot, toolkit, env, step):
    dump_state(toolkit.primitives, toolkit.state)
    samples = {f'{camera}-{size}': project_burner(robot, env.observation, camera, size)
               for camera in CAMERAS for size in (256, 1024)}
    assert all(s['frame'] == step - 1 for s in samples.values())
    return dict(step=step, eef=env.observation['robot0_eef_pos'].tolist(), samples=samples)


def track(url, case, actions, checkpoints, scratch):
    remote = AuditedRemote(url)
    env = LiberoEnv(remote, native_policy_inputs=True, **SPEC, variant=case)
    toolkit = None
    try:
        robot, toolkit = build_robot(env, scratch / 'artifacts',
                                     memory=MemoryManager(root=scratch / 'memory', memory_access='read_only'))
        initial = remote.reply['environment_reproducibility']['initial_state_fingerprint']
        generated, shots = [], []

        def advance(action):
            env.step(action)
            generated.append(np.asarray(action).tolist())

        for action in actions:
            advance(action)
            if len(generated) in checkpoints:
                shots.append(capture(robot, toolkit, env, len(generated)))
        if case == 'BASE':
            for target in VIEWPOINTS:
                for _ in range(80):
                    delta = np.array(target) - env.observation['robot0_eef_pos']
                    if np.linalg.norm(delta) < .015:
                        break
                    advance([*np.clip(delta / .05, -.45, .45), 0, 0, 0, -1])
                else:
                    raise AssertionError(('failed to reach camera viewpoint', target))
                shots.append(capture(robot, toolkit, env, len(generated)))
        audit = remote.reply['sensor_audit']
        assert audit['trigger_step'] == (None if case == 'BASE' else TRIGGER)
        return initial, generated, shots
    finally:
        if toolkit is not None:
            toolkit.close()
        env.close()


def run(url, archive):
    actions = [entry['requested'] for entry in archive['official']['BASE']['actions']]
    runs = {}
    steps = set()
    for case in CASES:
        with TemporaryDirectory(prefix='pyrua-stove-projection-') as folder:
            state, actions, shots = track(url, case, actions, steps, Path(folder))
        if case == 'BASE':
            initial = state
            steps = {shot['step'] for shot in shots}
        else:
            assert initial == state
            assert steps == {shot['step'] for shot in shots}
        wrist_positions = [shot['samples']['wrist-1024']['camera_to_world'] for shot in shots]
        assert len(shots) == len(VIEWPOINTS)
        assert np.linalg.norm(np.diff(np.asarray(wrist_positions)[:, :3, 3], axis=0), axis=1).min() > .03
        runs[case] = shots
        print(case, 'measured geometry at', sorted(steps), flush=True)
    for shots in zip(*runs.values()):
        assert np.ptp([shot['eef'] for shot in shots], axis=0).max() < 1e-6
    centers = np.array([cam['center_m'] for shots in runs.values()
                        for shot in shots for cam in shot['samples'].values()])
    max_dist = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1).max()
    print('Greatest center separation', max_dist, flush=True)
    assert max_dist < CENTER_TOLERANCE, (max_dist, centers)
    return dict(passed=True, initial_state_fingerprint=initial, actions=actions,
                compared_centers=len(centers), maximum_pair_distance_m=float(max_dist), measurements=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(args.url, json.loads(args.archive.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + '\n')
