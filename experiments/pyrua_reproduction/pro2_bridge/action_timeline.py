"""Align official motion, tool calls and available image evidence for archived episodes."""

import argparse
import base64
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from math import dist
from pathlib import Path

from .grasp_archive import jsonl


MOTIONS = {"move_to", "move_pose", "rotate_wrist", "rotate_pitch",
           "set_gripper", "release", "pi0_pick", "pi0_doubled"}
GEOMETRY = {"segment", "back_project", "region_center"}


def primitive_spans(events):
    pending = None
    spans = []
    for item in events:
        if item["event"] == "primitive_start":
            if pending is not None:
                raise ValueError("Unexpected overlapping primitive calls")
            pending = item
        elif item["event"] == "primitive_end":
            if pending is None or pending["name"] != item["name"] or item["step"] < pending["step"]:
                raise ValueError("Primitive return has no matching start")
            spans.append(dict(name=pending["name"], start=pending["step"], end=item["step"],
                              arguments=pending["arguments"], time=pending["time_unix"]))
            pending = None
    if pending is not None:
        raise ValueError("Primitive started without a return record")
    return spans


def goal_objects(first):
    predicates = (g["predicate"].split(":") for g in first.get("goal_predicate_progress", []))
    return sorted({p[1] for p in predicates if p[0] in {"in", "on"} and len(p) > 2})


def planner_image_outputs(episode):
    by_bytes = defaultdict(list)
    for camera in ("agentview", "wrist"):
        for suffix in ("", "_high"):
            for path in (episode / f"{camera}{suffix}.png").glob("*.png"):
                meta_path = episode / f"{camera}_metadata.json" / f"{path.stem}.json"
                if not meta_path.is_file():
                    continue
                source = json.loads(meta_path.read_text()).get("frame_step")
                by_bytes[sha256(path.read_bytes()).digest()].append(
                    dict(camera=camera, state_index=int(path.stem), source_step=source,
                         archive_image=str(path.relative_to(episode)))
                )
    admits = sorted((j["time_unix"], j["index"]) for j in
                    jsonl(episode.parent / "requests.jsonl") if j["event"] == "request_admitted")
    timestamps = [time for time, _ in admits]
    shots = []
    for rollout in sorted((episode.parent / "rollout-evidence").rglob("*.jsonl")):
        with rollout.open() as stream:
            for line in stream:
                outer = json.loads(line)
                payload = outer.get("payload") or {}
                if outer["type"] != "response_item" or payload.get("type") != "function_call_output":
                    continue
                output = payload.get("output")
                if not isinstance(output, list):
                    continue
                for content in output:
                    if content.get("type") != "input_image":
                        continue
                    url = content.get("image_url") or ""
                    if not url.startswith("data:image/") or ";base64," not in url:
                        continue
                    raw = base64.b64decode(url.split(",", 1)[1], validate=True)
                    matches = by_bytes.get(sha256(raw).digest(), [])
                    index = bisect_right(timestamps, datetime.fromisoformat(outer["timestamp"]).timestamp())
                    shots.append(dict(call_id=payload["call_id"], matches=matches,
                                      next_admitted_request=admits[index][1] if index < len(admits) else None))
    return shots


def read_episode(row):
    episode = Path(row["archive_directory"])
    events = jsonl(episode / "pro2-events.jsonl")
    calls = jsonl(episode / "calls.jsonl")
    observations = [event for event in events if event["event"] == "observation"]
    steps = int(row["steps"])
    if [obs["step"] for obs in observations] != list(range(steps + 1)):
        raise ValueError(f"Incomplete observation chain: {episode}")
    spans = [s for s in primitive_spans(events) if s["name"] in MOTIONS and s["end"] > s["start"]]
    motion_at = {step: span for span in spans for step in range(span["start"] + 1, span["end"] + 1)}
    vla_frames = []
    for event in events:
        if event["event"] == "vla_action_bounds":
            step = event["step"]
            sources = observations[step].get("frames", {})
            vla_frames.append(dict(step=step, chunk_length=event["chunk_length"], source_frames={
                key: sources.get(key + "_policy_calibration_depth")
                for key in ("agentview", "robot0_eye_in_hand")
            }))
    geometry = [
        dict(index=c["index"], tool=c["tool"], time=c["started_at"], arguments=c["kwargs"],
             state_index=c["summary"].get("step"), xyz=c["summary"].get("world_xyz"))
        for c in calls if c["tool"] in GEOMETRY and c["ok"] and isinstance(c["summary"], dict)
    ]
    targets = goal_objects(observations[0])
    audits = [o.get("audit") or {} for o in observations]
    motion = [audit.get("motion") or {} for audit in audits]
    applied = [audit.get("action_transform") for audit in audits]
    commands = [a["effective"][6] if a is not None else m.get("gripper_command")
                for a, m in zip(applied, motion, strict=True)]
    open_edges = []
    previous = None
    for step, command in enumerate(commands[1:], 1):
        if command is not None and command < 0 and previous is not None and previous >= 0:
            span = motion_at.get(step)
            open_edges.append(dict(step=step, primitive=span["name"] if span else None,
                                   request_step=span["start"] if span else None,
                                   source=("official_transformed_action" if applied[step] is not None
                                           else "server_received_command")))
        previous = command
    for edge in open_edges:
        start = edge["step"]
        before = motion[start - 1].get("gripper_qpos")
        physical_opening = None
        if before is not None:
            aperture = abs(before[0] - before[1])
            for step in range(start, len(motion)):
                command = commands[step]
                qpos = motion[step].get("gripper_qpos")
                if command is None or command >= 0 or qpos is None:
                    break
                if abs(qpos[0] - qpos[1]) >= aperture + .002:
                    physical_opening = step
                    break
        edge["first_aperture_increase_2mm"] = physical_opening
    target_events = {}
    for target in targets:
        items = [m.get("objects", {}).get(target) for m in motion]
        if any(item is None for item in items):
            target_events[target] = dict(valid_steps=sum(item is not None for item in items))
            continue
        initial_z = items[0]["xyz"][2]
        stable = [step for step in range(3, len(items))
                  if all(item["bilateral_gripper_contact"] and item["xyz"][2] >= initial_z + .02
                         for item in items[step-2:step+1])]
        reliable = set(stable)
        starts = [step - 2 for step in stable if step - 1 not in reliable]
        lost = [dict(step=step, xyz=items[step]["xyz"], gripper_command=commands[step])
                for step in range(1, len(items))
                if items[step-1]["bilateral_gripper_contact"] and not items[step]["bilateral_gripper_contact"]]
        transport = []
        for start in starts:
            travel = next((step for step in range(start + 2, len(items))
                           if step in reliable and dist(
                               observations[start]["eef_pos"][:2], observations[step]["eef_pos"][:2]) >= .01
                           and all(items[k]["bilateral_gripper_contact"] for k in range(start, step + 1))), None)
            if travel is not None:
                span = motion_at.get(travel)
                transport.append(dict(step=travel, primitive=span["name"] if span else None,
                                      request_step=span["start"] if span else None))
        target_events[target] = dict(valid_steps=len(items), stable_starts=starts,
                                     loaded_travel_detected=transport, losses=lost)
    return dict(
        episode_id=row["episode_id"], suite=row["suite"], task=row["base_task_id"], seed=row["seed"],
        variant=row["case_id"], success=row["success"], stop=row["stop"], episode=str(episode),
        visual_tool_calls=[dict(index=c["index"], tool=c["tool"], arguments=c["kwargs"],
                                time=c["started_at"], summary=c["summary"]) for c in calls
                           if c["tool"] in {"artifact", "view_env_state"}],
        geometry_outputs=geometry, motion_calls=spans, opening_command_edges=open_edges,
        planner_image_outputs=planner_image_outputs(episode),
        vla_input_frames=vla_frames, object_events=target_events,
        last_action=motion_at.get(steps), motion_gripper_steps=sum(
            m.get("gripper_command") is not None for m in motion[1:]),
        final_subgoals=observations[-1].get("goal_predicate_progress"),
        video=str(episode / "episode.mp4") if (episode / "episode.mp4").is_file() else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = [read_episode(r) for r in json.loads(args.archive.read_text())["rows"]]
    stats = Counter(episodes=len(rows), videos=sum(bool(r["video"]) for r in rows),
                    geometry_outputs=sum(len(r["geometry_outputs"]) for r in rows),
                    opening_command_edges=sum(len(r["opening_command_edges"]) for r in rows),
                    opening_edges_with_visible_aperture_increase=sum(
                        e["first_aperture_increase_2mm"] is not None
                        for r in rows for e in r["opening_command_edges"]),
                    vla_inputs=sum(len(r["vla_input_frames"]) for r in rows),
                    planner_image_outputs=sum(len(r["planner_image_outputs"]) for r in rows),
                    exact_planner_image_byte_matches=sum(
                        bool(e["matches"]) for r in rows for e in r["planner_image_outputs"]),
                    episodes_with_effective_gripper_trace=sum(r["motion_gripper_steps"] > 0 for r in rows),
                    episodes_with_terminal_motion_tool=sum(r["last_action"] is not None for r in rows))
    with args.output.open("w") as stream:
        stream.write(json.dumps(dict(summary=stats)) + "\n")
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(dict(stats))


if __name__ == "__main__":
    main()
