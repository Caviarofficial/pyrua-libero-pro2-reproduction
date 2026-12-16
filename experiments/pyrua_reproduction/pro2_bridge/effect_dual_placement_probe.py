"""Compare co-timed views without mixing different 3-D landmarks."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from .effect_independent_relation import RelationObservation, independent_relation
from .effect_visible_placement_probe import CALIBRATION_MARGIN_M, MIN_DURATION, shadow


MAX_MARKER_SHIFT_M = 0.03
STABILITY_INTERVAL = 2


def stationary_planar(row, prior):
    """Use only within-view differences; missing evidence cannot prove settling."""
    if row["relation"] is not True:
        return row["relation"]
    if prior is None or prior["relation"] is not True:
        return None
    current = np.asarray(row["target_xyz_m"]) - row["reference_xyz_m"]
    previous = np.asarray(prior["target_xyz_m"]) - prior["reference_xyz_m"]
    # Each frame already accounts for depth spread and calibration.
    error = row["error_m"] + prior["error_m"] + CALIBRATION_MARGIN_M
    if np.linalg.norm(current - previous) + error <= MAX_MARKER_SHIFT_M:
        return True
    return None


def receipt(rows, *, assume_unheld):
    attachment = () if assume_unheld else None
    return asdict(
        independent_relation(
            [
                RelationObservation(
                    "bound_marker", "rim", "source_step", step, state, attachment
                )
                for step, state in rows
            ],
            minimum_duration=MIN_DURATION,
            maximum_gap=1,
        )
    )


def compare(agent, side):
    a_samples, b_samples = agent["samples"], side["samples"]
    assert [r["step"] for r in a_samples] == [r["step"] for r in b_samples]
    result = []
    for i, (a, b) in enumerate(zip(a_samples, b_samples, strict=True)):
        before_a = (
            a_samples[i - STABILITY_INTERVAL] if i >= STABILITY_INTERVAL else None
        )
        before_b = (
            b_samples[i - STABILITY_INTERVAL] if i >= STABILITY_INTERVAL else None
        )
        a_state, b_state = (
            stationary_planar(a, before_a),
            stationary_planar(b, before_b),
        )
        usable = {state for state in (a_state, b_state) if state is not None}
        # A view that cannot assess a point neither supports nor vetoes it.
        combined = next(iter(usable)) if len(usable) == 1 else None
        confirmed = a_state if a_state is not None and a_state == b_state else None
        result.append(
            dict(
                step=a["step"],
                oblique=a_state,
                side=b_state,
                complementary=combined,
                agreed=confirmed,
                disagreement=len(usable) > 1,
            )
        )
    return {
        "samples": result,
        "assume_unheld_fixture": {
            field: receipt([(r["step"], r[field]) for r in result], assume_unheld=True)
            for field in ("oblique", "side", "complementary", "agreed")
        },
        "without_attachment": receipt(
            [(r["step"], r["complementary"]) for r in result], assume_unheld=False
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("oblique_bindings", type=Path)
    parser.add_argument("side_bindings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    oblique = json.loads(args.oblique_bindings.read_text())
    side = json.loads(args.side_bindings.read_text())
    if set(oblique) != set(side):
        raise ValueError("Both views must declare the same case set")
    result = {}
    for name, seeds in oblique.items():
        a = shadow(args.captures / name, seeds, restrict_start_surface=True)
        b = shadow(
            args.captures / name / "sideview", side[name], restrict_start_surface=True
        )
        result[name] = dict(
            oblique=a,
            side=b,
            dual=compare(a, b),
            binding={"oblique": seeds, "side": side[name]},
        )
        print(
            name,
            result[name]["dual"]["assume_unheld_fixture"]["complementary"]["current"][
                "verdict"
            ],
            flush=True,
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
