"""Re-segment the D02 fixture observations with the original SAM3 service."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .container_geometry import basket_rim
from .sensor import camera_frame


def run(root, sam, masks):
    cache = {}
    for block in sorted(root.glob("*-D02")):
        for variant in ("BASE", "D02"):
            paths = sorted(block.glob(f"{variant}-*.npz"))
            for file in paths[:2]:
                with np.load(file, allow_pickle=False) as packet:
                    rgb, _, meta = camera_frame(packet, "agentview", policy=True)
                    digest = hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()
                    start = time.monotonic()
                    reused = digest in cache
                    if not reused:
                        cache[digest] = sam.segment(rgb, text_prompt="woven basket", min_score=.2)
                    segment = cache[digest]
                    entry = {"block": block.name, "variant": variant, "capture": file.name,
                             "source_step": meta["frame_step"], "segmentation_reused": reused,
                             "segmentation_seconds": time.monotonic() - start, "score": segment.score}
                    if segment.found:
                        name = f"{block.name}-{file.stem}.npz"
                        np.savez_compressed(masks / name, mask=segment.mask)
                        entry["mask_file"] = name
                        entry.update(basket_rim(packet, "agentview", segment.mask, policy=True))
                    else:
                        entry["reason"] = segment.reason
                    yield entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sam", required=True)
    args = parser.parse_args()
    service = Sam3Client(HttpRpcClient(args.sam), timeout_s=180)
    masks = args.output.with_suffix(".masks")
    masks.mkdir(exist_ok=False)
    with args.output.open("x") as stream:
        for entry in run(args.evidence, service, masks):
            print(json.dumps(entry), file=stream, flush=True)


if __name__ == "__main__":
    main()
