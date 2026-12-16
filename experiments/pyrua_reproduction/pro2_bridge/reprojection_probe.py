"""Score saved closed-gripper Pro2.0 policy packets without simulator labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .grasp_short_probe import projected_tip
from .reprojection_grasp import compare_grasp_projection, grasp_anchor
from .sensor import camera_frame


def measure(directory, sam):
    reference = None
    minimum_z = float("inf")
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as packet:
            step = int(packet["observation_step"])
            eef_z = float(packet["robot0_eef_pos"][2])
            minimum_z = min(minimum_z, eef_z)
            if reference is None and eef_z - minimum_z >= .006:
                rgb, _, meta = camera_frame(packet, "agentview", policy=True)
                # Prompt on the jaw interior instead of along the outer finger tip.
                point = projected_tip(packet, meta, extension_m=-.008)
                m = sam.segment(rgb, point=list(point), min_score=.2)
                if not m.found:
                    continue
                reference = grasp_anchor(packet, m.mask)
                if reference is not None:
                    yield dict(event="anchor", step=step, points=len(reference.xyz), point=point,
                               confidence=m.score, mask_fraction=float(np.mean(m.mask)),
                               local_quantiles=np.quantile(reference.local, [.05,.5,.95], axis=0).tolist())
            elif reference is not None:
                score = compare_grasp_projection(reference, packet)
                if score is not None:
                    yield dict(event="sample", step=step, **score)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sam", required=True)
    a = p.parse_args()
    sam = Sam3Client(HttpRpcClient(a.sam), timeout_s=90)
    with a.output.open("x") as stream:
        for d in sorted(x for x in a.archive.iterdir() if x.is_dir()):
            for row in measure(d, sam):
                print(json.dumps(dict(archive=d.name, **row)), file=stream, flush=True)


if __name__ == "__main__":
    main()
