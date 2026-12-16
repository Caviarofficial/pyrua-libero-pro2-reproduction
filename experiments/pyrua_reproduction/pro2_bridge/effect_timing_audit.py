"""Locate observable motion discrepancies and the next archived action boundary."""

import argparse
from collections import Counter
import json
from math import dist, isfinite
from pathlib import Path

from .action_timeline import primitive_spans
from .grasp_archive import jsonl


def position(value):
    return (isinstance(value, list) and len(value) == 3
            and all(isinstance(axis, (int, float)) and isfinite(axis) for axis in value))


def audit(timeline):
    folder = Path(timeline["episode"])
    events = jsonl(folder / "pro2-events.jsonl")
    observations = {row["step"]: row for row in events if row["event"] == "observation"}
    spans = primitive_spans(events)
    actions = [span for span in spans if span["end"] > span["start"]]
    openings = sorted(row["step"] for row in timeline["opening_command_edges"])
    checks = []
    for index, span in enumerate(actions):
        if span["name"] != "move_to":
            continue
        args = span["arguments"]
        target = args.get("xyz")
        tol = args.get("tol", .012)
        step = span["end"]
        actual = observations[step].get("eef_pos")
        next_action = actions[index + 1] if index + 1 < len(actions) else None
        next_open = next((candidate for candidate in openings if candidate > step), None)
        if not position(target) or not position(actual):
            outcome, residual = "unknown", None
        else:
            residual = dist(target, actual)
            outcome = "outside_position_tolerance" if residual >= tol else "within_position_tolerance"
        checks.append({"start": span["start"], "return": step, "position_effect": outcome,
                       "residual_m": residual, "tolerance_m": tol,
                       "next_motion": None if next_action is None else {
                           "name": next_action["name"], "start": next_action["start"],
                           "first_effective_step": next_action["start"] + 1},
                       "next_observed_opening_edge": next_open})
    return {key: timeline[key] for key in ("episode_id", "suite", "task", "seed", "variant", "success", "stop")} | {
        "checks": checks, "first_position_discrepancy": next(
            (check for check in checks if check["position_effect"] == "outside_position_tolerance"), None),
        "object_effect": "unknown_without_independently_bound_object_measurements",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [audit(row) for row in jsonl(args.timeline) if "episode_id" in row]
    if len(rows) != 132 or len({row["episode_id"] for row in rows}) != 132:
        raise ValueError("Expected 132 distinct frozen episodes")
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(Counter(check["position_effect"] for row in rows for check in row["checks"]))
    print(Counter(row["success"] for row in rows if row["first_position_discrepancy"] is not None))


if __name__ == "__main__":
    main()
