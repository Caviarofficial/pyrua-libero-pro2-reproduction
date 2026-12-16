"""Score camera-compensated matches without granting them authority."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from .effect_calibration_replay import EXTENT_KEYS, RecordedCaptureAdapter
from .effect_camera_alignment import match_aligned, warp_gray
from .effect_pick_archive_shadow import replay
from .effect_reacquisition import OFFSETS
from .effect_rgbd_replay import unproject


class CameraAlignmentShadow(RecordedCaptureAdapter):
    """Try compensated matching only when the original track is insufficient."""

    def prepare(self, name, arguments, observation):
        self.shadow_diagnostics = {"camera_alignment_checks": []}
        self.warped = None
        return super().prepare(name, arguments, observation)

    def displacements(self, packet, seed):
        measured = super().displacements(packet, seed)
        if len(measured) >= 3:
            return measured
        record = dict(seed=list(seed), continuous_tracks=len(measured))
        self.shadow_diagnostics["camera_alignment_checks"].append(record)
        if np.allclose(packet["pose"], self.initial_packet["pose"], atol=1e-6, rtol=0):
            record["reason"] = "camera_pose_unchanged"
            return measured
        if self.tracker.size != self.tracker.shape[::-1]:
            record["reason"] = "unverified_resampled_camera_grid"
            return measured
        if self.warped is None:
            self.warped = warp_gray(packet, self.initial_packet)
        match = match_aligned(self.frames[0], self.warped, np.asarray(seed))
        record["alignment"] = asdict(match)
        if match.pixel is None:
            return measured
        x, y = (np.asarray(match.pixel) + OFFSETS).T
        to_pixels = self.warped.source_pixels[y, x]
        keep = (to_pixels >= 0).all(axis=1)
        from_pixels = (np.asarray(seed) + OFFSETS)[keep]
        to_pixels = to_pixels[keep]
        _, distinct = np.unique(to_pixels, axis=0, return_index=True)
        rebound = self.displacements_from_tracks(packet, from_pixels[distinct], to_pixels[distinct])
        record["alignment_tracks"] = len(rebound)
        return rebound


def scale_packet(packet, size=256):
    """Use center-aligned intrinsics on a common image grid for the fixture."""
    shape = packet["rgb"].shape[:2]
    sx, sy = size / shape[1], size / shape[0]
    projection = np.array([[sx, 0., (sx - 1) / 2], [0., sy, (sy - 1) / 2], [0., 0., 1.]])
    return {**packet,
            "rgb": cv2.resize(packet["rgb"], (size, size), interpolation=cv2.INTER_AREA),
            "depth": cv2.resize(packet["depth"], (size, size), interpolation=cv2.INTER_NEAREST_EXACT),
            "k": projection @ packet["k"]}


def evaluate_fixtures(root, bindings):
    results = []
    for group, seeds in bindings.items():
        for case in ("camera_only", "clear_and_camera"):
            path = root / group / f"{case}.npz"
            with np.load(path, allow_pickle=False) as archive:
                start, end = [scale_packet({k: archive[f"{k}_{index}"] for k in EXTENT_KEYS})
                              for index in (0, len(archive["frames"]) - 1)]
            warped = warp_gray(end, start)
            initial = cv2.cvtColor(start["rgb"], cv2.COLOR_RGB2GRAY)
            for region, seed in seeds.items():
                scaled_seed = np.rint((np.asarray(seed) + .5) / 4 - .5).astype(int)
                match = match_aligned(initial, warped, scaled_seed)
                record = dict(group=group, case=case, region=region, alignment=asdict(match))
                if match.pixel is not None:
                    x, y = match.pixel
                    p1 = unproject(start, scaled_seed)
                    p2 = unproject(end, warped.source_pixels[y, x])
                    if p1 is not None and p2 is not None:
                        record["delta_m"] = (p2 - p1).tolist()
                results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sealed", type=Path, nargs="+")
    parser.add_argument("--calibration-fixtures", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())
    result = dict(controlled=evaluate_fixtures(args.calibration_fixtures, calibration["bindings"]),
                  archived={})
    for path in args.sealed:
        contents = path.read_bytes()
        rows = json.loads(contents)
        rescored = [
            row | replay(row, row["pair_error_allowance_m"], adapter_type=CameraAlignmentShadow)
            | dict(continuous_effect=row["effect"]) for row in rows
        ]
        result["archived"][path.name] = dict(baseline_sha256=sha256(contents).hexdigest(), rows=rescored)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for fixture in result["controlled"]:
        print(fixture)
    for cohort in result["archived"].values():
        for row in cohort["rows"]:
            if row.get("camera_alignment_checks"):
                print(row["suite"], row["seed"], row["variant"], row["effect"], row["camera_alignment_checks"])


if __name__ == "__main__":
    main()
