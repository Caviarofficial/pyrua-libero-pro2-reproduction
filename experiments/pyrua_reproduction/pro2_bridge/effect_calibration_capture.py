"""Capture independent stationary and measured motion fixtures in Pro2.0."""

import argparse
import json
from pathlib import Path

import numpy as np

from .environment import DualResolutionAdapter


GROUPS = (
    ("development", 0, 154, "alphabet_soup_1"),
    ("development", 2, 154, "salad_dressing_1"),
    ("holdout", 4, 155, "ketchup_1"),
    ("holdout", 5, 155, "tomato_sauce_1"),
)
CASES = (
    ("stationary", 0.0, 0.0),
    ("camera_only", 0.0, 0.04),
    ("small", 0.01, 0.0),
    ("boundary", 0.02, 0.0),
    ("clear", 0.05, 0.0),
    ("clear_and_camera", 0.05, 0.04),
)
CAMERA = "agentview"
STEPS = 32


def capture(root, split, task, seed, target_name):
    adapter = DualResolutionAdapter()
    try:
        adapter.create(
            dict(
                suite="libero_object",
                task_id=task,
                variant="BASE",
                seed=seed,
                init_state_id=0,
                control_mode="relative",
                camera_height=1024,
                camera_width=1024,
                max_steps=280,
                camera_names=[CAMERA, "robot0_eye_in_hand"],
            )
        )
        env = adapter._env.env
        sim = env.sim
        target = env.objects_dict[target_name].joints[0]
        reference = env.objects_dict["basket_1"].joints[0]
        origin = sim.data.get_joint_qpos(target).copy()
        camera = sim.model.camera_name2id(CAMERA)
        initial_camera = sim.model.cam_pos[camera].copy()
        prefix = root / f"{split}-{task}-{seed}"
        prefix.mkdir()
        judge = {}
        for name, target_shift, camera_shift in CASES:
            images = []
            packets = {}
            measured = []
            for index in range(STEPS + 1):
                fraction = index / STEPS
                position = origin.copy()
                position[2] += target_shift * fraction
                sim.data.set_joint_qpos(target, position)
                sim.model.cam_pos[camera] = initial_camera + np.array(
                    [0.0, camera_shift * fraction, 0.0]
                )
                sim.forward()
                if index in (0, STEPS):
                    rgb, depth = sim.render(1024, 1024, camera_name=CAMERA, depth=True)
                    cal = adapter.camera_calibration(sim, CAMERA, 1024, 1024)
                    for key, value in dict(
                        rgb=rgb[::-1],
                        depth=depth[::-1],
                        k=cal[:9].reshape(3, 3),
                        pose=cal[9:25].reshape(4, 4),
                        near=cal[25],
                        far=cal[26],
                        source_step=index,
                    ).items():
                        packets[f"{key}_{index}"] = value
                    measured.append(
                        sim.data.get_joint_qpos(target)[:3]
                        - sim.data.get_joint_qpos(reference)[:3]
                    )
                else:
                    rgb = sim.render(1024, 1024, camera_name=CAMERA)
                # Store the 4x4 area averages in RGB; the scorer converts to gray.
                images.append(
                    np.rint(
                        rgb[::-1].reshape(256, 4, 256, 4, 3).mean(axis=(1, 3))
                    ).astype(np.uint8)
                )
            np.savez_compressed(
                prefix / f"{name}.npz", frames=np.asarray(images), **packets
            )
            judge[name] = (measured[1] - measured[0]).tolist()
        (prefix / "offline_judge.json").write_text(json.dumps(judge, indent=2) + "\n")
    finally:
        adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    for group in GROUPS:
        capture(args.output, *group)
        print(*group, flush=True)


if __name__ == "__main__":
    main()
