"""Measure short RGB-D changes around model-free Pro2.0 drop fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .container_geometry import mask_cloud
from .sensor import camera_frame
from .opening_track_probe import locate


def pose_rotation(quat):
    vector = np.asarray(quat[:3], dtype=float)
    scalar = float(quat[3])
    length = np.linalg.norm(vector)
    if length < 1e-12:
        return np.eye(3)
    axis = vector / length
    angle = 2 * np.arctan2(length, scalar)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def projected_tip(packet, camera_meta, *, extension_m=.01):
    xyz = packet["robot0_eef_pos"]
    approach_axis = pose_rotation(packet["robot0_eef_quat_xyzw"])[:, 2]
    camera = np.linalg.solve(camera_meta["extrinsic_cam2world"],
                             np.r_[xyz + extension_m * approach_axis, 1.])
    if camera[2] <= 0:
        raise ValueError("Gripper tip is behind the camera")
    uv = camera_meta["intrinsic_K"] @ camera[:3]
    return tuple(int(x) for x in np.rint(uv[:2] / uv[2])[::-1])


def measure(file, sam, prompt, cache, tracking=None):
    with np.load(file, allow_pickle=False) as packet:
        rgb, _, meta = camera_frame(packet, "agentview", policy=True)
        seed = None
        match_score = None
        if tracking is not None:
            center, template = tracking
            match_score, y, x = locate(template, rgb, center, max_offset_px=23)
            if match_score < .5:
                return dict(capture=file.name, source_step=meta["frame_step"],
                            match_score=match_score, reason="target_patch_not_matched")
            seed = [y, x]
        key = (prompt, tuple(seed or ()), hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest())
        start = time.monotonic()
        reused = key in cache
        if not reused:
            spec = {"point": seed} if seed is not None else {"text_prompt": prompt}
            cache[key] = sam.segment(rgb, **spec, min_score=.2)
        segment = cache[key]
        out = dict(capture=file.name, source_step=meta["frame_step"], score=segment.score,
                   point_rc=seed, match_score=match_score,
                   segmentation_reused=reused, segmentation_seconds=time.monotonic() - start)
        if not segment.found:
            return {**out, "reason": segment.reason}
        cloud = mask_cloud(packet, "agentview", segment.mask, policy=True)
        if len(cloud) < 12:
            return {**out, "reason": "too_few_depth_points"}
        center = np.median(cloud, axis=0)
        grip = packet["robot0_eef_pos"]
        rotation = pose_rotation(packet["robot0_eef_quat_xyzw"])
        return {**out, "points": len(cloud), "center_world_m": center.tolist(),
                "center_in_gripper_m": ((center - grip) @ rotation).tolist(),
                "eef_world_m": grip.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sam", required=True)
    parser.add_argument("--track-point", action="store_true")
    parser.add_argument("--tip-seed", action="store_true")
    args = parser.parse_args()
    sam = Sam3Client(HttpRpcClient(args.sam), timeout_s=180)
    cache = {}
    with args.output.open("x") as stream:
        for block in sorted(args.evidence.glob("*-D18")):
            prompt = "cream cheese box" if block.name.startswith("t1-") else "chocolate pudding box"
            for variant in ("BASE", "D18"):
                captures = sorted(block.glob(f"{variant}-*.npz"))
                tracking = None
                if args.track_point or args.tip_seed:
                    # First-frame points identified visually, without simulator state.
                    seeds = {"t1-s142-D18": (148, 95), "t1-s143-D18": (150, 98),
                             "t8-s142-D18": (120, 65), "t8-s143-D18": (120, 65)}
                    center = seeds[block.name]
                    with np.load(captures[0], allow_pickle=False) as packet:
                        rgb, _, camera = camera_frame(packet, "agentview", policy=True)
                        if args.tip_seed:
                            center = projected_tip(packet, camera)
                    y, x = center
                    patch = cv2.cvtColor(rgb[y-5:y+5, x-5:x+5], cv2.COLOR_RGB2GRAY)
                    tracking = (center, patch)
                for path in captures:
                    out = measure(path, sam, prompt, cache, tracking=tracking)
                    print(json.dumps(dict(block=block.name, variant=variant, prompt=prompt, **out)),
                          file=stream, flush=True)


if __name__ == "__main__":
    main()
