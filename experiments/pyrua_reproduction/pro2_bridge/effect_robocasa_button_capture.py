"""Isolate microwave contact-event observability in RoboCasa without a policy."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


def main():
    from robocasa.utils.env_utils import create_env

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    cameras = ("robot0_agentview_left", "robot0_agentview_right")
    env = create_env("TurnOnMicrowave", robots="PandaOmron", seed=args.seed, split="target",
                     camera_names=list(cameras), camera_depths=True)
    try:
        obs = env.reset()
        states, judge = [], []
        prior_rgb = {}
        microwave = env.microwave
        event = f"{microwave.name}_start_button"
        for label in ("initial", "no_contact", "start_contact", "released"):
            contacted = label == "start_contact"
            if label != "initial":
                # Perturb the task fixture's contact input, not the policy's
                # observation. Carry no planted event into the image scorer.
                with patch.object(env, "check_contact", side_effect=lambda gripper, geom: contacted and geom == event):
                    microwave.update_state(env)
            cameras_data = {}
            for camera in cameras:
                rgb, depth = env.sim.render(256, 256, camera_name=camera, depth=True)
                cameras_data[camera] = {"rgb": sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
                                        "depth": sha256(np.ascontiguousarray(depth).tobytes()).hexdigest()}
                if camera in prior_rgb:
                    change = np.abs(rgb.astype(np.int16) - prior_rgb[camera])
                    cameras_data[camera].update(changed_pixels=int(np.count_nonzero(change.max(axis=2))),
                                                max_channel_delta=int(change.max()))
                prior_rgb[camera] = rgb.copy()
            states.append({"step": len(states), "camera_hashes": cameras_data})
            judge.append({"phase": label, "injected_contact": contacted,
                          "device_on": bool(microwave.get_state()["turned_on"]),
                          "official_success": bool(env._check_success())})
        unchanged_geometry = all(all(x["camera_hashes"][c]["depth"] == states[0]["camera_hashes"][c]["depth"]
                                    for c in cameras) for x in states)
        result = {"task": env.get_ep_meta().get("lang"), "seed": args.seed,
                  "observation_keys_at_reset": sorted(obs),
                  "visual_trace": states,
                  "offline_judge": judge, "unchanged_depth_geometry": unchanged_geometry,
                  "inference": "identical_render_packets_cannot_identify_contact_or_device_state"
                  if all(x["camera_hashes"] == states[0]["camera_hashes"] for x in states)
                  and len({row["device_on"] for row in judge}) > 1 else "needs_image_review"}
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(result["inference"], judge)
    finally:
        env.close()


if __name__ == "__main__":
    main()
