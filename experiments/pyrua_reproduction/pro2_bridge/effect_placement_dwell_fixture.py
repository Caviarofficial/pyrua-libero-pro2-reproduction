"""Measure whether first placement success survives an independent physics window."""

import argparse
import json
from pathlib import Path

import numpy as np

from .environment import DualResolutionAdapter


class RGBDTrace:
    """Save only camera observations, outside the judge output."""

    def __init__(self, root, adapter, *, side_view=False):
        self.root = root
        self.adapter = adapter
        root.mkdir(parents=True, exist_ok=False)
        self.views = [("agentview", root)]
        if side_view:
            side = root / "sideview"
            side.mkdir()
            self.views.append(("sideview", side))

    def __call__(self, sim, step):
        for camera, root in self.views:
            rgb, depth = sim.render(512, 512, camera_name=camera, depth=True)
            cal = self.adapter.camera_calibration(sim, camera, *depth.shape)
            np.savez_compressed(
                root / f"{step:02d}.npz",
                rgb=rgb[::-1],
                depth=depth[::-1],
                k=cal[:9].reshape(3, 3),
                pose=cal[9:25].reshape(4, 4),
                near=cal[25],
                far=cal[26],
                source_step=step,
            )
        named = self.adapter._env.env._observables
        proprio = {
            key: named["robot0_" + key]._sensor({}).tolist()
            for key in ("eef_pos", "eef_quat", "gripper_qpos")
        }
        with (self.root / "proprioception.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(source_step=step, **proprio)) + "\n")

    def prepare(self, sim):
        """Aim the fixture-only side camera at a fixed point on the work surface."""
        if len(self.views) == 1:
            return
        from robosuite.utils.transform_utils import mat2quat

        camera = sim.model.camera_name2id("sideview")
        if sim.model.cam_bodyid[camera] != 0:
            raise ValueError("The fixture side camera must be world-mounted")
        position = np.array([-0.20, 0.94, 0.86])
        backward = position - [-0.02, 0.20, 0.03]
        backward /= np.linalg.norm(backward)
        right = np.cross([0.0, 0.0, 1.0], backward)
        right /= np.linalg.norm(right)
        up = np.cross(backward, right)
        quat = mat2quat(np.column_stack((right, up, backward)))
        sim.model.cam_pos[camera] = position
        sim.model.cam_quat[camera] = quat[[3, 0, 1, 2]]


def field(
    adapter,
    target,
    reference,
    offset,
    velocity,
    reset_init,
    seed,
    *,
    relocate_after=None,
    capture=None,
):
    adapter.reset(reset_init, seed)
    env = adapter._env.env
    sim = env.sim
    entity = env.objects_dict[target].joints[0]
    support = env.objects_dict[reference].joints[0]
    start = sim.data.get_joint_qpos(entity).copy()
    ref = sim.data.get_joint_qpos(support)
    start[:3] = ref[:3] + np.array([offset, 0.0, 0.19])
    sim.data.set_joint_qpos(entity, start)
    sim.data.set_joint_qvel(entity, np.array([velocity, 0.0, 0.0, 0.0, 0.0, 0.0]))
    if capture is not None:
        capture.prepare(sim)
    sim.forward()
    iterations = int(round(1 / (env.control_freq * sim.model.opt.timestep)))
    result = []
    moved = None
    first_true = None
    for i in range(33):
        if (
            relocate_after is not None
            and first_true is not None
            and i == first_true + relocate_after
        ):
            shifted_support = sim.data.get_joint_qpos(support).copy()
            shifted_support[1] += 0.28
            sim.data.set_joint_qpos(support, shifted_support)
            sim.forward()
            moved = i
        loc = sim.data.get_joint_qpos(entity)
        rel = loc[:3] - sim.data.get_joint_qpos(support)[:3]
        satisfied = bool(adapter._env.check_success())
        if satisfied and first_true is None:
            first_true = i
        result.append(dict(step=i, relative_xyz_m=rel.tolist(), success=satisfied))
        if capture is not None:
            capture(sim, i)
        for _ in range(iterations):
            sim.step()
    return result, moved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture-dir", type=Path)
    parser.add_argument("--side-view", action="store_true")
    args = parser.parse_args()
    if args.side_view and args.capture_dir is None:
        parser.error("--side-view requires --capture-dir")
    groups = [(2, "salad_dressing_1"), (4, "ketchup_1")]
    cases = [
        ("center", 0.0, 0.0),
        ("horizontal_impulse", 0.0, 0.65),
        ("rim_offset", 0.105, 0.0),
        ("outside", 0.24, 0.0),
        ("relocated_after_first_success", 0.0, 0.0),
    ]
    seed, initial = 156, 0
    rounds = []
    for task, target in groups:
        adapter = DualResolutionAdapter()
        try:
            adapter.create(
                dict(
                    suite="libero_object",
                    task_id=task,
                    variant="BASE",
                    seed=seed,
                    init_state_id=initial,
                    control_mode="relative",
                    camera_height=1024,
                    camera_width=1024,
                    max_steps=280,
                    camera_names=["agentview", "robot0_eye_in_hand"],
                )
            )
            for name, offset, velocity in cases:
                capture = (
                    RGBDTrace(
                        args.capture_dir / f"{task}-{name}",
                        adapter,
                        side_view=args.side_view,
                    )
                    if args.capture_dir is not None
                    else None
                )
                samples, moved = field(
                    adapter,
                    target,
                    "basket_1",
                    offset,
                    velocity,
                    initial,
                    seed,
                    relocate_after=1
                    if name == "relocated_after_first_success"
                    else None,
                    capture=capture,
                )
                first = next((s["step"] for s in samples if s["success"]), None)
                print(task, name, first, samples[-1]["success"], flush=True)
                rounds.append(
                    dict(
                        task=task,
                        seed=seed,
                        init=initial,
                        case=name,
                        offset_m=offset,
                        known_horizontal_velocity_m_s=velocity,
                        first_satisfied=first,
                        final_satisfied=samples[-1]["success"],
                        relocation_step=moved,
                        samples=samples,
                    )
                )
        finally:
            adapter.close()
    args.output.write_text(json.dumps(rounds, indent=2) + "\n")


if __name__ == "__main__":
    main()
