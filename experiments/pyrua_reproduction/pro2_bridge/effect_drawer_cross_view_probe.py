"""Compare calibrated cross-camera matches in archived RoboCasa drawer fixtures."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from .effect_camera_alignment import match_aligned, warp_gray
from .effect_rgbd_replay import unproject


BINDINGS = {
    11: {"drawer_handle": (357, 309), "fixed_handle": (314, 159)},
    23: {"drawer_handle": (379, 311), "fixed_handle": (313, 147)},
}


def read_packet(root, camera, index):
    with np.load(root / f"robot0_agentview_{camera}-{index:02d}.npz", allow_pickle=False) as saved:
        return dict(saved)


def compare(root, seed):
    initial = read_packet(root, "right", 0)
    gray = cv2.cvtColor(initial["rgb"], cv2.COLOR_RGB2GRAY)
    results = []
    for index, state in enumerate(("closed", "partially_open", "fully_open", "reclosed")):
        endpoint = read_packet(root, "left", index)
        warp = warp_gray(endpoint, initial)
        report = {}
        for label, pixel in BINDINGS[seed].items():
            match = match_aligned(gray, warp, np.asarray(pixel))
            report[label] = {"match": asdict(match)}
            if match.pixel is not None:
                x, y = match.pixel
                start = unproject(initial, pixel)
                end = unproject(endpoint, warp.source_pixels[y, x])
                if start is not None and end is not None:
                    report[label]["delta_m"] = (end - start).tolist()
        deltas = [item.get("delta_m") for item in report.values()]
        results.append(dict(seed=seed, state=state, matches=report,
                            relative_displacement_m=float(np.linalg.norm(
                                np.asarray(deltas[0]) - deltas[1])) if all(d is not None for d in deltas) else None))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [row for seed in BINDINGS for row in compare(args.capture_root / f"v2-open-drawer-seed{seed}-bounded", seed)]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(row["seed"], row["state"], row["relative_displacement_m"],
              [item["match"]["reason"] for item in row["matches"].values()])


if __name__ == "__main__":
    main()
