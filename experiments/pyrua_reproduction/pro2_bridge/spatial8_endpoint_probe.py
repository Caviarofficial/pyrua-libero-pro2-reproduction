"""Measure end-of-pick visible geometry in all eight archived Spatial 8 runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .container_geometry import mask_cloud
from .grasp_development_probe import packet
from .sensor import camera_frame


PICKED_PIXELS = {
    (142, "BASE"): (157, 224), (142, "D01"): (190, 247),
    (142, "D14"): (160, 234), (142, "S11"): (158, 228),
    (143, "BASE"): (151, 244), (143, "D01"): (190, 249),
    (143, "D14"): (160, 239), (143, "S11"): (151, 244),
}


def inspect(root, seed, variant, sam):
    episode_paths = sorted(root.rglob("pro2-events.jsonl"))
    candidates = []
    for path in episode_paths:
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        config = rows[0]
        if (config.get("seed"), config.get("variant")) != (seed, variant):
            continue
        if any(r["event"] == "official_outcome" for r in rows):
            candidates.append((path.parent, rows))
    (episode, events), = candidates
    step = next(e["step"] for e in events if e["event"] == "primitive_end" and e["name"] == "pi0_pick")
    metadata = [(p.stem, json.loads(p.read_text())) for p in sorted(
        (episode / "agentview_metadata.json").glob("*.json"))]
    (index, meta), = (x for x in metadata if x[1]["frame_step"] == step - 1)
    obs = packet(episode, index, meta)
    rgb, _, _ = camera_frame(obs, "agentview")
    mark = PICKED_PIXELS[seed, variant]
    mask = sam.segment(rgb, point=list(mark), min_score=.2)
    visible = {}
    if mask.found:
        cloud = mask_cloud(obs, "agentview", mask.mask)
        if len(cloud) > 20:
            visible["target_world_visual_m"] = np.median(cloud, axis=0).tolist()
    archived = json.loads((episode / "states.json").read_text())
    current = next(s["state"] for s in archived["steps"] if f'{s["step_idx"]:02d}' == index)
    x, y = current["robot0_gripper_qpos"]
    eef = current["robot0_eef_pos"]
    if visible:
        visible["target_to_gripper_xy_m"] = float(np.linalg.norm(np.subtract(
            visible["target_world_visual_m"][:2], eef[:2])))
    # Official identity and contacts are used to score the visual measurements only.
    reply = next(e for e in events if e["event"] == "observation" and e["step"] == step)
    objects = reply["audit"]["motion"]["objects"]
    target = objects["akita_black_bowl_1"]
    label_xy = target["xyz"][:2]
    distances = sorted((float(np.linalg.norm(np.subtract(r["xyz"][:2],
                        visible["target_world_visual_m"][:2]))), name)
                       for name, r in objects.items()) if visible else []
    return dict(seed=seed, variant=variant, step=step, source_frame=meta["frame_step"],
                point=mark, sam_score=mask.score, aperture_m=abs(x-y),
                eef_xyz=eef, nearest_audit_body_to_visual_point=distances[0][1] if distances else None,
                audit_target_distance_m=float(np.linalg.norm(np.subtract(
                    label_xy, visible["target_world_visual_m"][:2]))) if visible else None,
                audit_contact=target["bilateral_gripper_contact"],
                bilateral=[name for name in objects if objects[name]["bilateral_gripper_contact"]], **visible)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sam", required=True)
    args = p.parse_args()
    client = Sam3Client(HttpRpcClient(args.sam), timeout_s=90)
    with args.output.open("x") as stream:
        for seed, variant in PICKED_PIXELS:
            result = inspect(args.root, seed, variant, client)
            print(json.dumps(result), file=stream, flush=True)


if __name__ == "__main__":
    main()
