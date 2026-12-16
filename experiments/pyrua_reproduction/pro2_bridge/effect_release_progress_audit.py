"""Measure causal observation windows around release and official progress loss."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path

from .action_timeline import primitive_spans
from .effect_segment_archive import asset, summarize_segments, time_after
from .grasp_archive import jsonl


def goals(observation):
    return {entry["predicate"]: entry["satisfied"]
            for entry in observation.get("goal_predicate_progress", [])}


def motion_state(observation):
    return (observation.get("audit") or {}).get("motion") or {}


def release_contact(observations, step):
    known = [motion_state(observations[i]).get("objects")
             for i in range(max(0, step - 3), step)]
    if not all(known):
        return None
    return sorted(name for name, state in known[-1].items() if state.get("bilateral_gripper_contact"))


def placement_goals(observation, objects, final):
    if objects is None:
        return []
    keys = [p for p in goals(observation) if p.startswith(("in:", "on:"))
            and p.split(":")[1] in objects]
    return [dict(predicate=p, before=goals(observation)[p], at_turn_end=goals(final)[p]) for p in keys]


def request_images(row):
    output = defaultdict(list)
    for shot in row["planner_image_outputs"]:
        output[shot["next_admitted_request"]].extend(shot["matches"])
    return output


def audit_releases(row, episode, observations, admissions, spans):
    images = request_images(row)
    calls = jsonl(episode / "calls.jsonl")
    segments = summarize_segments(episode, calls)
    coordinates = []
    for call in calls:
        result = call.get("summary")
        if call["tool"] not in {"back_project", "region_center"} or not call["ok"] or not isinstance(result, dict):
            continue
        state = result.get("step")
        point = result.get("world_xyz") or result.get("center_xyz")
        if state is None or point is None:
            continue
        camera = call["kwargs"].get("camera", "agentview")
        coordinates.append(dict(index=call["index"], tool=call["tool"], camera=camera, xyz=point,
                                end=time_after(call), frame_step=asset(episode, camera, state).get("frame_step")))
    by_step = {(span["name"], span["start"]): span for span in spans}
    result = []
    for edge in row["opening_command_edges"]:
        step = edge["step"]
        span = by_step.get((edge["primitive"], edge["request_step"]))
        command_time = observations[step]["time_unix"]
        commit_step = step - 1 if span is None else span["start"]
        commit_time = command_time if span is None else span["time"]
        frame = max(0, commit_step - 1)
        request = next((r for r in reversed(admissions) if r["time_unix"] < commit_time), None)
        recent = images[request["index"]] if request else []
        current = [m for m in recent if m["source_step"] == frame]
        ready_masks = [m for m in segments if m["end"] < commit_time and m["frame_step"] == frame]
        ready_points = [m for m in coordinates if m["end"] < commit_time and m["frame_step"] == frame]
        if span is not None:
            boundary = span["end"]
        else:
            boundary = step
        physical_open = edge["first_aperture_increase_2mm"]
        objects = release_contact(observations, step)
        props = placement_goals(observations[step - 1], objects, observations[boundary])
        for p in props:
            deadline = min(max(observations), max(boundary, step + 20))
            p["after_20_steps_or_tool_return"] = goals(observations[deadline])[p["predicate"]]
            p["stable_in_following_window"] = any(
                all(goals(observations[i])[p["predicate"]] for i in range(sample, sample + 3))
                for sample in range(step, deadline - 1)
            )
        result.append(edge | dict(commit_step=commit_step, commit_source_step=frame, commit_time=commit_time,
                                  opened_with_goal_contact=any(not p["before"] for p in props)
                                  if physical_open is not None else False,
                                  boundary=boundary, contact_preceding_command=objects, judge_goals=props,
                                  prior_request=request["index"] if request else None,
                                  exact_images_in_prior_request=current,
                                  confirmed_image_in_prior_request=bool(recent),
                                  fresh_mask_before_commit=ready_masks,
                                  fresh_coordinates_before_commit=ready_points))
    return result


def predicate_runs(states):
    cursor = 0
    for value, block in groupby(states):
        size = sum(1 for _ in block)
        yield value, cursor, cursor + size - 1
        cursor += size


def progress_losses(observations, spans, admissions, images):
    losses = []
    for predicate in goals(observations[0]):
        series = [goals(obs).get(predicate) for obs in observations.values()]
        if any(value is None for value in series):
            raise ValueError(f"Missing official progress for {predicate}")
        runs = list(predicate_runs(series))
        for index, (old, _, new_start) in enumerate(runs[:-1]):
            if not old:
                continue
            _, first, lost_until = runs[index + 1]
            assert first == new_start + 1
            span = next((item for item in spans if item["start"] < first <= item["end"]), None)
            commit_time = span["time"] if span else observations[first]["time_unix"]
            request = next((r for r in reversed(admissions) if r["time_unix"] < commit_time), None)
            after = next((r for r in admissions if r["time_unix"] > observations[first]["time_unix"]), None)
            motions_after_loss = [item for item in spans if item["start"] >= first]
            next_motion = motions_after_loss[0] if motions_after_loss else None
            losses.append(dict(predicate=predicate, true_run_start=runs[index][1],
                               satisfied_at_reset=series[0], loss_start=first, loss_end=lost_until,
                               sustained_three_steps=lost_until-first >= 2,
                               regained_at=lost_until+1 if lost_until+1<len(series) else None,
                               terminal=lost_until==len(series)-1,
                               executing_primitive=span,
                               precommit_request=request["index"] if request else None,
                               postloss_request=after["index"] if after else None,
                               exact_loss_images_in_next_request=[
                                   image for image in (images[after["index"]] if after else [])
                                   if image["source_step"] is not None and image["source_step"] >= first-1],
                               request_precedes_next_command=after is not None and next_motion is not None
                               and after["time_unix"] < next_motion["time"]))
    return losses


def audit(row):
    episode = Path(row["episode"])
    events = jsonl(episode / "pro2-events.jsonl")
    observations = {event["step"]: event for event in events if event["event"] == "observation"}
    assert list(observations) == list(range(len(observations)))
    spans = [s for s in primitive_spans(events) if s["end"] > s["start"]]
    admissions = [event for event in jsonl(episode.parent / "requests.jsonl") if event["event"] == "request_admitted"]
    releases = audit_releases(row, episode, observations, admissions, spans)
    losses = progress_losses(observations, spans, admissions, request_images(row))
    return {k: row[k] for k in ("episode_id", "suite", "task", "seed", "variant", "episode", "success")} | {
        "releases": releases, "losses": losses, "steps": max(observations)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [audit(row) for row in jsonl(args.timeline) if "episode_id" in row]
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    edges = [x for row in rows for x in row["releases"]]
    losses = [x for row in rows for x in row["losses"]]
    opened = [x for x in edges if x["opened_with_goal_contact"]]
    print(Counter(episodes=len(rows), edges=len(edges),
                  physical_aperture=sum(x["first_aperture_increase_2mm"] is not None for x in edges),
                  opening_with_unsatisfied_target_contact=len(opened),
                  exact_images_at_commit=sum(bool(x["exact_images_in_prior_request"]) for x in opened),
                  fresh_masks_at_commit=sum(bool(x["fresh_mask_before_commit"]) for x in opened),
                  fresh_coordinates_at_commit=sum(bool(x["fresh_coordinates_before_commit"]) for x in opened),
                  reported_losses=len(losses),
                  three_steps_or_more=sum(x["sustained_three_steps"] for x in losses),
                  terminal_losses=sum(x["terminal"] for x in losses)))


if __name__ == "__main__":
    main()
