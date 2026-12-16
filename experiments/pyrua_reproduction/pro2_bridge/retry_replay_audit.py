"""Measure coverage and potential harm of a repeated-grasp intervention."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .grasp_archive import jsonl, load


def parameters(call):
    args = dict(call["kwargs"])
    prompt = str(args.pop("prompt", "")).lower()
    args.pop("max_chunks", None)
    return " ".join(prompt.split()), args


def inspect(trial):
    source = Path(trial["archive_directory"])
    states = {x["step"]: x for x in jsonl(source / "pro2-events.jsonl")
              if x["event"] == "observation"}
    calls = {c["index"]: c for c in jsonl(source / "calls.jsonl")}
    opportunities = []
    for last, current in zip(trial["picks"], trial["picks"][1:]):
        previous, new = calls[last["call_index"]], calls[current["call_index"]]
        if last["primitive_success"] is not False or parameters(previous) != parameters(new):
            continue
        observations_equal = states[last["end"]]["images"] == states[current["start"]]["images"]
        zero_step_gap = last["end"] == current["start"]
        target = current["audit"]["label"]
        recovered = target == "held_at_return"
        known = target in {"held_at_return", "not_held_at_return", "lost_at_return",
                           "contact_without_stable_lift"}
        opportunities.append(dict(id=trial["id"] if "id" in trial else trial["episode_id"],
            suite=trial["suite"], task=trial["base_task_id"], seed=trial["seed"],
            condition=trial["case_id"], previous_end=last["end"], retry_begin=current["start"],
            retry_end=current["end"], retry_steps=current["end"]-current["start"],
            observation_equal=observations_equal, zero_step_gap=zero_step_gap,
            same_chunk_budget=previous["kwargs"].get("max_chunks")==new["kwargs"].get("max_chunks"),
            primitive_retry_success=current["primitive_success"],
            target_recovery=recovered if known else None, official_episode_success=trial["success"]))
    return opportunities


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    archive = load(a.archive)
    rows = [x for trial in archive["rows"] if trial["diagnosis"] == "inspected" for x in inspect(trial)]
    exact = [x for x in rows if x["observation_equal"] and x["zero_step_gap"] and x["same_chunk_budget"]]
    out = dict(episodes=len(archive["rows"]), examples=rows,
               repeat_same_prompt_and_thresholds=len(rows),
               repeat_from_identical_images_and_budget=len(exact),
               exact_retries_environment_steps=sum(x["retry_steps"] for x in exact),
               exact_retry_outcomes=dict(Counter(str(x["target_recovery"]) for x in exact)),
               exact_retry_primitive_outcomes=dict(Counter(str(x["primitive_retry_success"]) for x in exact)))
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k:v for k,v in out.items() if k!="examples"}))


if __name__ == "__main__":
    main()
