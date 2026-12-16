"""Reproduce the manually annotated development-set grasp probe."""

import argparse
import json
from pathlib import Path
from dataclasses import asdict
import cv2
import numpy as np

from .grasp_observer import observe_grasp

def pose(raw):
    x,y,z,w = raw['robot0_eef_quat']
    q=np.array([x,y,z]); qnorm=np.linalg.norm(q)
    out=np.eye(4)
    if qnorm>1e-10:
        out[:3,:3]=cv2.Rodrigues(2*np.arctan2(qnorm,w)*q/qnorm)[0]
    out[:3,3]=raw['robot0_eef_pos']
    return out
def packet(root, index, meta):
    im=cv2.imread(str(root/'agentview.png'/f'{index}.png'), cv2.IMREAD_COLOR)
    im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    with np.load(root/'agentview_depth.npz'/f'{index}.npz',allow_pickle=False) as archive:
        meters=archive['array'].astype(float)
    near,far=meta['depth_near'],meta['depth_far']
    depth=(1-near/meters)/(1-near/far)
    calibration=np.r_[np.array(meta['intrinsic_K']).ravel(),np.array(meta['extrinsic_cam2world']).ravel(),
                      near,far,meta['frame_step'],-1.]
    return dict(agentview_image=im,agentview_depth=depth,agentview_calibration_depth=calibration)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.annotations.read_text())
    results = []
    for row in rows:
        root = Path(row["episode"])
        marks = row["ellipses"]
        steps = row["observation_steps"]
        indices = row["archive_indices"]
        poses = {f"{x['step_idx']:02d}": x["state"]
                 for x in json.loads((root / "states.json").read_text())["steps"]}
        metadata = [json.loads((root / "agentview_metadata.json" / f"{index}.json").read_text())
                    for index in indices]
        if [m["frame_step"] for m in metadata] != [step - 1 for step in steps]:
            raise ValueError("Annotation source frame does not match the raw observation step")
        obs = [packet(root, index, meta) for index, meta in zip(indices, metadata, strict=True)]
        masks = []
        for x, y, width, height in marks:
            mask = np.zeros((256, 256), np.uint8)
            cv2.ellipse(mask, (x, y), (width, height), 0, 0, 360, 255, -1)
            masks.append(mask)
        ev = observe_grasp(*obs, "agentview", *masks, *[pose(poses[i]) for i in indices],
                           noise_m=.008, min_lift_m=.02, roundtrip_px=1.)
        results.append({**row, **asdict(ev)})
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
