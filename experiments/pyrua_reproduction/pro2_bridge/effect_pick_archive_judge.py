"""Join sealed predictions with simulator motion and planner timing for scoring."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .action_timeline import MOTIONS
from .grasp_archive import jsonl


def score(row, target, reference):
    folder = Path(row["episode"])
    events = jsonl(folder / "pro2-events.jsonl")
    observations = {r["step"]: r for r in events if r["event"] == "observation"}
    call = next(item for item in jsonl(folder / "calls.jsonl") if item["tool"] == "pi0_pick")
    start, end = row["start"], row["end"]
    def objects(step):
        return observations[step]["audit"]["motion"]["objects"]

    def relative_z(step):
        pair = objects(step)
        return pair[target]["xyz"][2] - pair[reference]["xyz"][2]

    def contact(step):
        return objects(step)[target]["bilateral_gripper_contact"]

    lift = relative_z(end) - relative_z(start)
    expected = "supported" if lift >= .02 else "contradicted"
    exact_return = next(i for i, item in enumerate(events) if item["event"] == "primitive_end"
                        and item["name"] == "pi0_pick" and item["step"] == end)
    next_motion = next((item for item in events[exact_return + 1:]
                        if item["event"] == "primitive_start" and item["name"] in MOTIONS), None)
    return_time = events[exact_return]["time_unix"]
    request = next((item for item in jsonl(folder.parent / "requests.jsonl")
                    if item["event"] == "request_admitted" and item["time_unix"] > return_time), None)
    before_next = request is not None and (next_motion is None or request["time_unix"] < next_motion["time_unix"])
    verdict = row["effect"]["verdict"]
    native = call["summary"]["success"]
    return row | dict(expected=expected, official_relative_lift_m=lift, official_contact_at_return=contact(end),
                      contact_last_three_steps=all(contact(i) for i in range(end - 2, end + 1)),
                      target_goal_at_return=observations[end]["info"]["goal_predicate_progress"]
                      if "goal_predicate_progress" not in observations[end] and "info" in observations[end]
                      else observations[end].get("goal_predicate_progress"),
                      native_pick_success=native, raw_return_time=return_time,
                      next_existing_planner_request_index=request["index"] if request else None,
                      request_before_next_motion=before_next,
                      next_motion=dict(name=next_motion["name"], step=next_motion["step"]) if next_motion else None,
                      agrees_if_decided=(verdict == expected) if verdict != "unknown" else None,
                      added_timely_contradiction=verdict == expected == "contradicted" and native and before_next)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--judge-bindings", type=Path)
    args = parser.parse_args()
    evidence = args.predictions.read_bytes()
    bindings = (json.loads(args.judge_bindings.read_text()) if args.judge_bindings else {
        "libero_goal/3": ["akita_black_bowl_1", "plate_1"],
        "libero_spatial/0": ["akita_black_bowl_1", "cookies_1"],
    })
    rows = [score(row, *bindings[f"{row['suite']}/{row['task']}"]) for row in json.loads(evidence)]
    counts = Counter((row["expected"], row["effect"]["verdict"]) for row in rows)
    args.output.write_text(json.dumps({"prediction_sha256": sha256(evidence).hexdigest(),
                                       "added_timely_contradictions": sum(r["added_timely_contradiction"] for r in rows),
                                       "rows": rows}, indent=2) + "\n")
    print(counts)
    for r in rows:
        print(r["suite"], r["seed"], r["variant"], r["native_pick_success"],
              round(r["official_relative_lift_m"]*1000, 1), r["official_contact_at_return"],
              r["effect"]["verdict"],r["request_before_next_motion"], r["added_timely_contradiction"])


if __name__ == "__main__":
    main()
