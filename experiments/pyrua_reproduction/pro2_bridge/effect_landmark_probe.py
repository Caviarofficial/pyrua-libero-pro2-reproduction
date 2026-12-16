"""Evaluate a conservative seeded RGB landmark baseline on archived RGB-D."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .effect_receipt import RelativeSample, translation_effect
from .effect_rgbd_replay import unproject
from .effect_shadow import RelativeEffectRequest


def locate(initial, frame, seed, *, radius=4, min_score=.68, margin=.1):
    col, row = map(int, seed)
    template = initial[row-radius:row+radius+1, col-2*radius:col+2*radius+1]
    if template.shape != (2*radius+1, 4*radius+1) or template.std() < 2:
        return None, {"reason": "unusable_seed_patch"}
    y, x = max(0, row-75), max(0, col-80)
    crop = frame[y:row+140, x:col+81]
    peaks = []
    for scale in (.85, 1., 1.15, 1.3, 1.45, 1.6):
        patch = cv2.resize(template, None, fx=scale, fy=scale)
        h, w = patch.shape
        if h > crop.shape[0] or w > crop.shape[1]:
            continue
        scores = cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED)
        for _ in range(4):
            _, value, _, (u, v) = cv2.minMaxLoc(scores)
            peaks.append((float(value), x+u+w//2, y+v+h//2))
            scores[max(0,v-10):v+11, max(0,u-10):u+11] = -1.
    if not peaks:
        return None, {"reason": "empty_search"}
    best = max(peaks)
    score, u, v = best
    second = max((p[0] for p in peaks if (p[1]-u)**2+(p[2]-v)**2 > 10**2), default=-1.)
    separation = score-second
    accepted = score >= min_score and separation >= margin
    return ((u, v) if accepted else None), {
        "peak": [u, v], "score": score, "runner_up_margin": separation,
        "reason": "matched" if accepted else "weak_or_ambiguous_match"}


@dataclass(frozen=True)
class LandmarkBinding:
    entity: str
    reference: str
    entity_seed: tuple[int, int]
    reference_seed: tuple[int, int]
    error_m: float
    minimum_m: float
    expected_change: bool
    direction: tuple[float, float, float] | None = None


class BoundLandmarkObservation:
    """Read explicitly bound landmarks and return measurements in fixed axes."""

    def __init__(self, binding, seed_packet, *, matching_width=None):
        self.binding = binding
        height, width = seed_packet["rgb"].shape[:2]
        output_width = min(width, matching_width) if matching_width else width
        self.shape = (height, width)
        self.size = (output_width, round(height*output_width/width))
        self.scale = np.array([self.size[0]/width, self.size[1]/height])
        self.initial = self.gray(seed_packet)

    def gray(self, packet):
        image = cv2.cvtColor(packet["rgb"], cv2.COLOR_RGB2GRAY)
        return cv2.resize(image, self.size, interpolation=cv2.INTER_AREA) if image.shape[::-1] != self.size else image

    def scaled_seed(self, pixel):
        return tuple(np.rint((np.asarray(pixel) + .5) * self.scale - .5).astype(int))

    def point(self, packet, pixel):
        if pixel is None:
            return None
        raw_pixel = tuple(np.rint((np.asarray(pixel) + .5)/self.scale - .5).astype(int))
        return unproject(packet, raw_pixel)

    def observe(self, packet, *, reference_radius=20):
        binding = self.binding
        if packet["rgb"].shape[:2] != self.shape:
            return None, {"reason": "capture_resolution_changed"}
        gray = self.gray(packet)
        stamp = float(packet["source_step"])
        target_xy, target = locate(self.initial, gray, self.scaled_seed(binding.entity_seed))
        fixed_xy, fixed = locate(self.initial, gray, self.scaled_seed(binding.reference_seed),
                                 radius=reference_radius)
        target_xyz, fixed_xyz = self.point(packet, target_xy), self.point(packet, fixed_xy)
        sample = None
        if target_xyz is not None and fixed_xyz is not None:
            sample = RelativeSample(binding.entity, binding.reference, "source_step", stamp,
                                    tuple(target_xyz-fixed_xyz), binding.error_m)
        return sample, {"target": target, "reference": fixed}

    def prepare(self, packet):
        before, _ = self.observe(packet)
        if before is None:
            return None
        return RelativeEffectRequest(before, self.binding.minimum_m, self.binding.expected_change,
                                     self.binding.direction)


def replay(paths, entity_seed, reference_seed, *, reference_radius=20):
    rows = []
    tracker = None
    origin = None
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as packet:
            if tracker is None:
                binding = LandmarkBinding("bound_target", "bound_fixed_reference", tuple(entity_seed),
                                          tuple(reference_seed), .015, .04, True)
                tracker = BoundLandmarkObservation(binding, packet)
            measured, diagnostics = tracker.observe(packet, reference_radius=reference_radius)
            if i == 0:
                origin = measured
            else:
                effect = translation_effect(origin, measured, minimum_m=.04, expected_change=True)
                rows.append({"source": path.name, **diagnostics,
                             "effect": asdict(effect)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--entity-seed", type=int, nargs=2, required=True)
    parser.add_argument("--reference-seed", type=int, nargs=2, required=True)
    parser.add_argument("--reference-radius", type=int, default=20)
    parser.add_argument("packets", type=Path, nargs="+")
    args = parser.parse_args()
    result = replay(args.packets, args.entity_seed, args.reference_seed, reference_radius=args.reference_radius)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
