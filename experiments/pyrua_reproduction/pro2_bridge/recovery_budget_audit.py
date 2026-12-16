"""Audit post-drop step budgets against matched successful archived episodes."""

from collections import defaultdict
import argparse
import json
from math import dist
from pathlib import Path

from .grasp_archive import jsonl


def phase_times(row):
    source = Path(row["episode"]) / "pro2-events.jsonl"
    trace = jsonl(source)
    observations = [event for event in trace if event["event"] == "observation"]
    trigger = next(((o.get("audit") or {})["trigger_step"] for o in observations
                    if (o.get("audit") or {}).get("trigger_step") is not None), None)
    if row["variant"] == "D18" and trigger is None:
        raise ValueError(f"No official drop in preselected archival case: {source}")
    target, = row["object_events"]
    events = row["object_events"][target]
    boundary = trigger + 1 if trigger is not None else 0
    stable = next((s for s in events["stable_starts"] if s >= boundary), None)
    predicate = next((o["step"] for o in observations if any(
        g["satisfied"] and g["predicate"].startswith(f"in:{target}:")
        for g in o.get("goal_predicate_progress", []))), None)
    carry = None
    opening = None
    loss = None
    if stable is not None:
        for edge in row["opening_command_edges"]:
            if edge["step"] <= stable:
                continue
            before = observations[edge["step"] - 1]["audit"]["motion"]["objects"][target]
            if before["bilateral_gripper_contact"]:
                opening = edge["step"]
                break
        for span in row["motion_calls"]:
            start, end = span["start"], span["end"]
            if start < stable or (opening is not None and start >= opening):
                continue
            if span["name"] not in {"move_to", "move_pose"} or span["arguments"].get("gripper", 0) <= 0:
                continue
            eef0, eef1 = (observations[k]["eef_pos"] for k in (start, end))
            if dist(eef0[:2], eef1[:2]) >= .03:
                carry = start
                break
        loss = next((event["step"] for event in events["losses"]
                     if opening is not None and event["step"] >= opening), None)
    steps = observations[-1]["step"]
    limit = next(event["max_steps"] for event in trace
                 if event["event"] == "episode_configuration")
    return dict(case=row["variant"], task=int(row["task"]), seed=int(row["seed"]),
                id=row["episode_id"], trigger=trigger, stable=stable, carry=carry,
                opening=opening, loss=loss, predicate=predicate, episode_steps=steps,
                successful=row["success"] == "True", budget=limit,
                post_stable_budget=limit - stable if stable is not None else None,
                post_stable_to_success=(predicate - stable
                                        if stable is not None and predicate is not None else None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("timeline", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = [phase_times(row) for row in jsonl(args.timeline)
            if "/pyrua-phase3-" in row.get("episode", "") and row["variant"] in {"BASE", "D18"}]
    if len(rows) != 8 or len({(r["task"], r["seed"], r["case"]) for r in rows}) != 8:
        raise ValueError("Expected the four preselected phase-three BASE/D18 pairs")
    successful = defaultdict(list)
    for row in rows:
        if row["case"] == "BASE" and row["post_stable_to_success"] is not None:
            successful[row["task"]].append(row["post_stable_to_success"])
    for row in rows:
        if row["case"] == "D18":
            row["same_task_base_observed_completion_range"] = [
                min(successful[row["task"]]), max(successful[row["task"]])]
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
