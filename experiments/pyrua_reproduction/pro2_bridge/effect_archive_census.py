"""Inventory frozen evidence, without deriving object effects from the official judge."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .grasp_archive import jsonl


def inspect(row):
    folder = Path(row["episode"])
    events = jsonl(folder / "pro2-events.jsonl")
    observations = [event for event in events if event["event"] == "observation"]
    if [event["step"] for event in observations] != list(range(len(observations))):
        raise ValueError(f"Observation sequence differs for {row['episode_id']}")
    terminal = next(event for event in reversed(events) if event["event"].startswith("official_"))
    if terminal["episode_id"] != row["episode_id"]:
        raise ValueError(f"Incorrect episode identity: {folder}")
    calls = jsonl(folder / "calls.jsonl")
    flags = Counter()
    for call in calls:
        if not call["ok"]:
            flags["tool_error"] += 1
        summary = call.get("summary")
        if isinstance(summary, dict) and summary.get("success") is False:
            flags["primitive_reported_failure"] += 1
        if call["tool"] == "move_to" and isinstance(summary, dict):
            residual = summary.get("final_dist_m")
            if isinstance(residual, (float, int)) and residual > call["kwargs"].get("tol", .012):
                flags["tool_reports_position_residual_above_tolerance"] += 1

    last_frames = []
    stale = []
    for chunk in row["vla_input_frames"]:
        step = chunk["step"]
        if any(source is not None and source < max(0, step - 1) for source in chunk["source_frames"].values()):
            stale.append(step)
    for output in row["planner_image_outputs"]:
        last_frames.append({"admitted_request": output["next_admitted_request"],
                            "matching_source_steps": sorted({m["source_step"] for m in output["matches"]
                                                             if m["source_step"] is not None})})
    return {key: row[key] for key in ("episode_id", "suite", "task", "seed", "variant", "success", "stop")} | {
        "steps": len(observations) - 1, "motion_calls": len(row["motion_calls"]),
        "native_diagnostics": dict(flags), "stale_vla_proposal_steps": stale,
        "last_matched_planner_image": last_frames[-1] if last_frames else None,
        "object_effect": "unscored_pending_explicit_binding_and_visible_measurement",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [inspect(row) for row in jsonl(args.timeline) if "episode_id" in row]
    if len(rows) != 132 or len({row["episode_id"] for row in rows}) != 132:
        raise ValueError("Expected 132 distinct frozen episodes")
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(Counter({"episodes": len(rows), "successes": sum(str(r["success"]).lower() == "true" for r in rows),
                   "native_residual_episodes": sum(bool(r["native_diagnostics"].get(
                       "tool_reports_position_residual_above_tolerance")) for r in rows),
                   "stale_proposal_episodes": sum(bool(r["stale_vla_proposal_steps"]) for r in rows)}))


if __name__ == "__main__":
    main()
