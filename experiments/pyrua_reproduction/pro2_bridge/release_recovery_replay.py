"""Verify stage advice against four fixed-action D02 recovery geometries."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .grasp_archive import jsonl
from .placement_observer import PlacementTarget, release_recovery


def evaluate(path):
    trace = jsonl(path)
    event, = (row for row in trace if row["event"] == "visual_placement_target")
    terminal, = (row for row in trace if row["event"] == "official_result")
    if not terminal["server_receipt"]["success"]:
        raise ValueError(f"Recorded geometry has no successful official fixture: {path}")
    step = int(event["step"])
    x, y, z = event["target_xyz"]
    opening = np.asarray(event["opening_xy"])
    offsets = np.asarray(event["object_offsets_xy"])
    target = PlacementTarget(opening, offsets, (x, y, z), z + .075)
    transform = event["transform"]
    pivot = np.asarray(transform["pivot_xy_m"])
    move = np.asarray(transform["translation_xy_m"])
    cosine, sine = np.cos(transform["yaw_rad"]), np.sin(transform["yaw_rad"])
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    old_x, old_y = pivot + rotation.T @ (np.array([x, y]) - pivot - move)
    requirements = dict(holding_confirmed=True, geometry_step=step - 1, current_source_step=step - 1,
                        max_source_age=0, uncertainty_m=.022, descent_tolerance_m=.011)
    too_wide = PlacementTarget(opening, offsets * 4, (x, y, z), z + .075)
    cases = [
        ("old_location_counterfactual", target, (old_x, old_y, z), {}, "realign"),
        ("correct_xy_above", target, (x, y, z + .06), {}, "lower"),
        ("aligned", target, (x, y, z), {}, "release"),
        ("no_opening", None, (x, y, z), {}, "refresh_opening"),
        ("aged_opening", target, (x, y, z), {"current_source_step": step}, "refresh_opening"),
        ("unconfirmed_grasp", target, (x, y, z), {"holding_confirmed": False}, "verify_holding"),
        ("oversized_footprint", too_wide, (x, y, z), {}, "refresh_opening"),
    ]
    cases_output = []
    for name, geometry, xyz, extra, expected in cases:
        result = release_recovery(geometry, xyz, **(requirements | extra))
        if result.next_phase != expected:
            raise ValueError(f"{path.name}: {name} yielded {result.next_phase}, expected {expected}")
        cases_output.append(dict(source=path.name, episode_id=terminal["episode_id"], case=name,
                                 input_eef_xyz=xyz, evidence=asdict(result)))
    return cases_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs=4)
    args = parser.parse_args()
    results = [case for source in args.sources for case in evaluate(source)]
    args.output.write_text(json.dumps(
        dict(mode="archived_visible_geometry_counterfactual", source_episodes=len(args.sources),
             fixtures=results), indent=2, ensure_ascii=False,
    ) + "\n")
    print(f"Verified {len(results)} stage decisions from {len(args.sources)} fixture geometries")


if __name__ == "__main__":
    main()
