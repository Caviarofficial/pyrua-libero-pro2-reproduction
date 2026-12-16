"""Prepare an OpenDrawer observation fixture with the official judge separated."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    from PIL import Image
    from robocasa.utils.env_utils import create_env
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--fixture-fovy", type=float,
                        help="Optional wider view for an offline visibility fixture")
    args = parser.parse_args()
    cameras = ("robot0_agentview_left", "robot0_agentview_right")
    env = create_env("OpenDrawer", robots="PandaOmron", seed=args.seed, split="target",
                     camera_names=list(cameras), camera_depths=True)
    try:
        env.reset()
        if args.fixture_fovy is not None:
            for camera in cameras:
                env.sim.model.cam_fovy[env.sim.model.camera_name2id(camera)] = args.fixture_fovy
        args.output.mkdir(parents=True)
        verdict = {}
        fixture_state = {}
        for index, (state, fraction) in enumerate((("closed", 0.), ("partially_open", .3),
                                                   ("fully_open", 1.), ("reclosed", 0.))):
            env.drawer.set_door_state(fraction, fraction, env)
            env.sim.forward()
            for camera in cameras:
                rgb, depth = env.sim.render(640, 480, camera_name=camera, depth=True)
                k = get_camera_intrinsic_matrix(env.sim, camera, 480, 640)
                pose = get_camera_extrinsic_matrix(env.sim, camera)
                model = env.sim.model
                prefix = args.output / f"{camera}-{index:02d}"
                np.savez_compressed(prefix.with_suffix(".npz"), rgb=rgb[::-1], depth=depth[::-1],
                                    k=k, pose=pose, near=model.stat.extent*model.vis.map.znear,
                                    far=model.stat.extent*model.vis.map.zfar, source_step=index)
                Image.fromarray(rgb[::-1]).save(prefix.with_suffix(".png"))
            verdict[state] = bool(env._check_success())
            fixture_state[state] = env.drawer.get_door_state(env)
        (args.output / "judge.json").write_text(json.dumps({
            "task": env.get_ep_meta().get("lang"), "official_success": verdict,
            "fixture_fovy": args.fixture_fovy, "seed": args.seed,
            "offline_drawer_fraction": fixture_state}, indent=2) + "\n")
        print(verdict)
    finally:
        env.close()


if __name__ == "__main__":
    main()
