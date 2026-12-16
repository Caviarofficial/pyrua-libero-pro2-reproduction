"""Replay archived policy packets from a closed-gripper fixture without simulation."""

import argparse
import json
from pathlib import Path

import numpy as np
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .automatic_grasp import AutomaticGrasp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sam", required=True)
    args = parser.parse_args()
    segment = Sam3Client(HttpRpcClient(args.sam), timeout_s=90).segment
    with args.output.open("x") as stream:
        for directory in sorted(args.archive.glob("*")):
            def record(event):
                print(json.dumps(dict(archive=directory.name, **event)), file=stream, flush=True)

            observer = AutomaticGrasp(segment, record)
            for path in sorted(directory.glob("*.npz")):
                with np.load(path, allow_pickle=False) as packet:
                    observer.update(packet, (0, 0, 0, 0, 0, 0, 1), int(packet["observation_step"]))
            record({"event": "coverage", "final_phase": observer.phase,
                    "segment_calls": observer.segment_calls})


if __name__ == "__main__":
    main()
