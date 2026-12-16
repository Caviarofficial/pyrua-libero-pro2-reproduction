"""Derive a fixture geometry profile from the installed CAD and slider limits."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from .environment import DualResolutionAdapter


def geometry_profile(adapter, target):
    from robosuite.utils.transform_utils import quat2mat

    env = adapter._env.env
    sim = env.sim
    model = sim.model._model
    robot = env.robots[0]
    if len(env.robots) != 1 or len(robot.gripper.joints) != 2:
        raise ValueError("Profile covers only the two-slider fixture")
    joints = robot.gripper.joints
    ids = [sim.model.joint_name2id(name) for name in joints]
    if any(int(model.jnt_type[i]) != 2 or not int(model.jnt_limited[i]) for i in ids):
        raise ValueError("Expected limited linear slider joints")
    grip_indices = [
        sim.model.geom_name2id(name) for name in robot.gripper.contact_geoms
    ]
    positions = []
    for limits in product(*(model.jnt_range[i] for i in ids)):
        for name, value in zip(joints, limits):
            sim.data.set_joint_qpos(name, value)
        sim.forward()
        anchor = env._observables["robot0_eef_pos"]._sensor({})
        rotation = quat2mat(env._observables["robot0_eef_quat"]._sensor({}))
        positions.append((sim.data.geom_xpos[grip_indices] - anchor) @ rotation)
    positions = np.asarray(positions)
    low, high = positions.min(axis=0), positions.max(axis=0)
    centers = (low + high) / 2
    radii = np.linalg.norm((high - low) / 2, axis=1) + model.geom_rbound[grip_indices]
    target_model = env.objects_dict[target]
    target_indices = [
        sim.model.geom_name2id(name)
        for name in target_model.visual_geoms + target_model.contact_geoms
    ]
    root = sim.data.body_xpos[env.obj_body_id[target]]
    target_diameter = 2 * np.max(
        np.linalg.norm(sim.data.geom_xpos[target_indices] - root, axis=1)
        + model.geom_rbound[target_indices]
    )
    return dict(
        effector="arm0",
        attachment_kind="contact_required",
        local_spheres=[
            dict(geometry=name, center_m=center.tolist(), radius_m=float(radius))
            for name, center, radius in zip(robot.gripper.contact_geoms, centers, radii)
        ],
        target_diameter_m=float(target_diameter),
        public_slider_ranges=model.jnt_range[ids].tolist(),
        bounds_provenance="compiled CAD bound over all combinations of linear slider endpoints",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profiles = {}
    for task, target in ((2, "salad_dressing_1"), (4, "ketchup_1")):
        adapter = DualResolutionAdapter()
        try:
            adapter.create(
                dict(
                    suite="libero_object",
                    task_id=task,
                    variant="BASE",
                    seed=156,
                    init_state_id=0,
                    control_mode="relative",
                    camera_height=1024,
                    camera_width=1024,
                    max_steps=280,
                    camera_names=["agentview", "robot0_eye_in_hand"],
                )
            )
            profiles[str(task)] = geometry_profile(adapter, target)
        finally:
            adapter.close()
    args.output.write_text(json.dumps(profiles, indent=2) + "\n")


if __name__ == "__main__":
    main()
