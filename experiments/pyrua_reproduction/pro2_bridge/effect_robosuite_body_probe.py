"""Compare one read-only Lift effect observer on multiple Robosuite embodiments."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from .effect_receipt import RelativeSample, translation_effect
from .effect_rgbd_replay import unproject

FIXTURE_CASES = (
    ("initial", "agentview", 0.), ("same_pose_other_view", "frontview", 0.),
    ("lifted", "agentview", .12), ("lifted_other_view", "frontview", .12),
    ("returned", "agentview", 0.),
)


def visually_bound_cube(packet, workspace=None):
    """Fixture binding: one compact red object, independent of robot metadata."""
    signed = packet["rgb"].astype(np.int16)
    mask = ((signed[..., 0] > 50)
            & (signed[..., 0] - signed[..., 1] > 25)
            & (signed[..., 0] - signed[..., 2] > 25))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    matches = []
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < 12:
            continue
        col, row = np.rint(centers[index]).astype(int)
        if labels[row, col] != index:
            continue
        xyz = unproject(packet, (col, row))
        if xyz is not None and (workspace is None or np.all((xyz >= workspace[0]) & (xyz <= workspace[1]))):
            matches.append(xyz)
    return matches[0] if len(matches) == 1 else None


def observe(packet, step, workspace=None):
    xyz = visually_bound_cube(packet, workspace)
    return RelativeSample("visible_red_cube", "fixed_world", "fixture_capture", step,
                          tuple(xyz), .02) if xyz is not None else None


def capture(root, robot):
    import robosuite as suite
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix

    env = suite.make("Lift", robots=robot, seed=11, has_renderer=False, has_offscreen_renderer=True,
                     camera_names=["agentview", "frontview"], use_camera_obs=True,
                     camera_depths=True, camera_widths=256, camera_heights=256)
    try:
        env.reset()
        joint = env.cube.joints[0]
        origin = np.array(env.sim.data.get_joint_qpos(joint), copy=True)
        judge = []
        for step, (name, camera, z) in enumerate(FIXTURE_CASES):
            pose = origin.copy()
            pose[2] += z
            env.sim.data.set_joint_qpos(joint, pose)
            env.sim.forward()
            rgb, depth = env.sim.render(256, 256, camera_name=camera, depth=True)
            model = env.sim.model
            packet = dict(rgb=rgb[::-1], depth=depth[::-1],
                          k=get_camera_intrinsic_matrix(env.sim, camera, 256, 256),
                          pose=get_camera_extrinsic_matrix(env.sim, camera),
                          near=model.stat.extent*model.vis.map.znear,
                          far=model.stat.extent*model.vis.map.zfar)
            np.savez_compressed(root / f"{robot}-{step:02d}.npz", **packet)
            judge.append({"case": name, "fixture_z_displacement_m": z, "official_lift": bool(env._check_success())})
        return judge
    finally:
        env.close()


def replay(root, robot, workspace):
    observations = []
    before = None
    for step, (name, camera, _) in enumerate(FIXTURE_CASES):
        with np.load(root / f"{robot}-{step:02d}.npz", allow_pickle=False) as packet:
            after = observe(packet, step, workspace)
        if step == 0:
            before = after
        else:
            observations.append({"case": name, "camera": camera, "measurement": asdict(after) if after else None,
                                 "effect": asdict(translation_effect(before, after, minimum_m=.06,
                                                                     expected_change=True))})
    return {"robot": robot, "policy_actions": 0, "observations": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--robots", nargs="+", default=("Panda", "SpotWithArm"))
    parser.add_argument("--replay", action="store_true", help="Read RGB-D only, without creating environments")
    parser.add_argument("--table-workspace", action="store_true", help="Use the declared Lift table volume")
    args = parser.parse_args()
    if not args.replay:
        args.captures.mkdir(parents=True)
    workspace = np.array([[-.4, -.4, .75], [.4, .4, 1.12]]) if args.table_workspace else None
    comparisons = []
    for robot in args.robots:
        if not args.replay:
            judge = capture(args.captures, robot)
        result = replay(args.captures, robot, workspace)
        if not args.replay:
            result["offline_judge"] = judge
        comparisons.append(result)
    args.output.write_text(json.dumps(comparisons, indent=2) + "\n")
    for comparison in comparisons:
        print(comparison["robot"], [(r["case"], r["effect"]["verdict"]) for r in comparison["observations"]])


if __name__ == "__main__":
    main()
