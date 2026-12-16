"""Compare semantic basket-liner masks against the visible four-edge rim check."""

import argparse
import json
from pathlib import Path

import numpy as np
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .container_geometry import infer_rectangular_opening
from .sensor import camera_frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sam", required=True)
    p.add_argument("--liner-only", action="store_true")
    args = p.parse_args()
    sam = Sam3Client(HttpRpcClient(args.sam), timeout_s=90)
    prompts = ("white cloth inside basket",) if args.liner_only else (
        "basket opening", "white cloth inside basket", "white basket liner", "woven basket")
    blocks = sorted(args.fixture.glob("*-D02")) if args.liner_only else [args.fixture]
    files = [file for block in blocks for file in sorted(block.glob("D02-*.npz"))[:2]]
    with args.output.open("x") as stream:
        for file in files:
            with np.load(file, allow_pickle=False) as packet:
                rgb, _, _ = camera_frame(packet, "agentview", policy=True)
                for query in prompts:
                    result = sam.segment(rgb, text_prompt=query, min_score=.2)
                    fit = infer_rectangular_opening(packet, result.mask) if result.found else None
                    print(json.dumps(dict(block=file.parent.name, capture=file.name, prompt=query, score=result.score,
                                          mask_area=int(result.mask.sum()) if result.found else 0,
                                          opening_fit=fit)), file=stream, flush=True)


if __name__ == "__main__":
    main()
