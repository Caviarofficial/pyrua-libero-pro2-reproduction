"""Score explicitly bound RGB-D landmarks without access to simulator labels."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .effect_receipt import RelativeSample, translation_effect


def unproject(packet, pixel):
    col, row = pixel
    image = packet["depth"]
    if not (0 <= row < image.shape[0] and 0 <= col < image.shape[1]):
        return None
    depth = float(image[row, col])
    if not np.isfinite(depth) or not 0 <= depth < 1:
        return None
    near, far = float(packet["near"]), float(packet["far"])
    z = near / (1 - depth * (1 - near / far))
    camera_xyz = np.linalg.solve(packet["k"], [col, row, 1]) * z
    return (packet["pose"] @ np.r_[camera_xyz, 1])[:3]


def measure(root, binding, entity, reference, error_m):
    if binding.get("entity_pixel") is None or binding.get("reference_pixel") is None:
        return None
    with np.load(root / binding["capture"], allow_pickle=False) as packet:
        target = unproject(packet, binding["entity_pixel"])
        origin = unproject(packet, binding["reference_pixel"])
        if target is None or origin is None:
            return None
        # Fixture reference axes are fixed in world. The adapter must reject
        # rotating reference bodies or supply a full reference orientation.
        return RelativeSample(entity, reference, "source_step", float(packet["source_step"]),
                              tuple(target-origin), error_m)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    meta = json.loads(args.manifest.read_text())
    entity, reference = meta["entity"], meta["reference"]
    rows = []
    for group in meta["groups"]:
        origin = None
        for index, binding in enumerate(group["samples"]):
            sample = measure(args.captures, binding, entity, reference, meta["error_m"])
            if index == 0:
                origin = sample
                continue
            effect = translation_effect(origin, sample, minimum_m=meta["minimum_m"], expected_change=True)
            rows.append({"group": group["name"], "sample": binding, "before": asdict(origin) if origin else None,
                         "after": asdict(sample) if sample else None, "effect": asdict(effect)})
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
