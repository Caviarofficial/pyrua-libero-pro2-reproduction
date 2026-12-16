"""Score pre-bound Pro2.0 calibration fixtures with the continuous candidate."""

import argparse
from dataclasses import asdict, replace
import json
from math import ceil
from pathlib import Path

import numpy as np

from .effect_landmark_probe import LandmarkBinding
from .effect_pro2_rgbd import ContinuousPro2LandmarkAdapter
from .effect_receipt import RelativeSample
from .effect_shadow import UnavailableEffectRequest, assess_request


THRESHOLD_M = 0.02
EXTENT_KEYS = ("rgb", "depth", "k", "pose", "near", "far", "source_step")


class RecordedCaptureAdapter(ContinuousPro2LandmarkAdapter):
    def packet(self, observation):
        return observation


def observe(archive, target, reference):
    with np.load(archive, allow_pickle=False) as frames:
        sequence = frames["frames"]
        last = len(sequence) - 1
        a, b = ({key: frames[f"{key}_{i}"] for key in EXTENT_KEYS} for i in (0, last))
        binding = LandmarkBinding(
            "bound_target",
            "bound_reference",
            tuple(target),
            tuple(reference),
            0.0,
            THRESHOLD_M,
            True,
            (0.0, 0.0, 1.0),
        )
        adapter = RecordedCaptureAdapter(
            binding=binding,
            tool="fixture",
            camera="agentview",
            policy=False,
            receipt_step=None,
            seed_observation=a,
            matching_width=256,
        )
        request = adapter.prepare("fixture", {}, a)
        if isinstance(request, UnavailableEffectRequest):
            return request, None
        for index, rgb in enumerate(sequence[1:last], start=1):
            # Capture stored the production grid using 4x4 area averages.
            adapter.capture(
                dict(rgb=rgb.repeat(4, axis=0).repeat(4, axis=1), source_step=index)
            )
        adapter.capture(b)
        measured = adapter.observe(request, b)
    return request, measured


def read_group(root, group, seeds):
    return {p.stem: observe(p, **seeds) for p in sorted((root / group).glob("*.npz"))}


def scores(root, groups, bias_m):
    results = {}
    for group, rows in groups.items():
        truth = json.loads((root / group / "offline_judge.json").read_text())
        scored = {}
        for case, (request, measured) in rows.items():
            expected = (
                "supported" if truth[case][2] >= THRESHOLD_M - 1e-9 else "contradicted"
            )
            residual = None
            if isinstance(measured, RelativeSample):
                delta = np.array(measured.xyz_m) - request.before.xyz_m
                residual = float(np.linalg.norm(delta - truth[case]))
                measured = replace(measured, error_m=measured.error_m + bias_m)
            scored[case] = dict(
                expected=expected,
                truth_xyz_m=truth[case],
                residual_m=residual,
                bound_m=measured.error_m
                if isinstance(measured, RelativeSample)
                else None,
                effect=asdict(assess_request(request, measured, 0)),
            )
        results[group] = scored
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("bindings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bindings = json.loads(args.bindings.read_text())
    development = {
        group: read_group(args.captures, group, seeds)
        for group, seeds in bindings.items()
        if group.startswith("development-")
    }
    residuals = scores(args.captures, development, 0.0)
    available = [
        row["residual_m"]
        for group in residuals.values()
        for row in group.values()
        if row["residual_m"] is not None
    ]
    bias_m = ceil(max(available) * 1000) / 1000
    holdout = {
        group: read_group(args.captures, group, seeds)
        for group, seeds in bindings.items()
        if group.startswith("holdout-")
    }
    results = dict(
        bindings=bindings,
        correction_bound_m=bias_m,
        effect_threshold_m=THRESHOLD_M,
        development=scores(args.captures, development, bias_m),
        holdout=scores(args.captures, holdout, bias_m),
    )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for split in ("development", "holdout"):
        for group, cases in results[split].items():
            print(
                group,
                [
                    (
                        name,
                        round(case["residual_m"] * 1000, 2)
                        if case["residual_m"] is not None
                        else None,
                        case["effect"]["verdict"],
                    )
                    for name, case in cases.items()
                ],
            )
    print("calibration systematic displacement allowance", bias_m)


if __name__ == "__main__":
    main()
