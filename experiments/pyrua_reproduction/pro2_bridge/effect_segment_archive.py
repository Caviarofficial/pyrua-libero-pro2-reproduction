"""Audit which frozen segment tool results were available at a first-pick boundary."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from .action_timeline import MOTIONS
from .grasp_archive import jsonl


def time_after(call):
    return call["started_at"] + call["elapsed_s"]


def asset(episode, camera, state):
    p = episode / f"{camera}_metadata.json" / f"{state:02d}.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def matches_query(blob, args):
    if args.get("prompt"):
        return blob.get("mode") == "text" and blob.get("prompt") == args["prompt"]
    return blob.get("mode") == "point" and blob.get("point") == args.get("point")


def segment_assets(episode):
    assets = defaultdict(list)
    for directory in sorted(episode.glob("segment_*.json")):
        for path in sorted(directory.glob("*.json")):
            blob = json.loads(path.read_text())
            assets[blob["source_step"], blob["camera"]].append((path, blob))
    return assets


def summarize_segments(episode, calls):
    assets = segment_assets(episode)
    records = []
    for call in calls:
        if call["tool"] != "segment" or not call["ok"]:
            continue
        args, summary = call["kwargs"], call.get("summary")
        if not isinstance(summary, dict) or not summary.get("found") or summary.get("world_xyz") is None:
            continue
        state, camera = summary["step"], args["camera"]
        matched = [
            (path, blob) for path, blob in assets[state, camera]
            if matches_query(blob, args) and blob.get("world_xyz") == summary["world_xyz"]
        ]
        records.append(dict(index=call["index"], start=call["started_at"], end=time_after(call),
                            camera=camera, state=state, query=args.get("prompt"), point=args.get("point"),
                            frame_step=asset(episode, camera, state).get("frame_step"),
                            world_xyz=summary["world_xyz"], score=summary["score"],
                            artifact=str(matched[0][0].relative_to(episode)) if len(matched) == 1 else None))
    return records


def recover_mask(episode, relative):
    """Recover the original lossless overlay mask, validating the saved area."""
    path = episode / relative
    blob = json.loads(path.read_text())
    state, index = blob["source_step"], blob["segment_index"]
    original = episode / blob["image_artifact"] / f"{state:02d}.png"
    overlay = episode / f"segment_overlay_{index:02d}.png" / f"{state:02d}.png"
    a, b = (cv2.imread(str(p)) for p in (original, overlay))
    if a is None or b is None or a.shape != b.shape:
        return None
    mask = np.any(a != b, axis=-1)
    # Pure red pixels can be unchanged after blending. Accept only exact-area recovery.
    if mask.sum() != blob["n_pixels"]:
        return None
    return mask


def audit(row):
    episode = Path(row["episode"])
    first = next((motion for motion in row["motion_calls"] if motion["name"] == "pi0_pick"), None)
    key = {k: row[k] for k in ("episode_id", "suite", "task", "seed", "variant", "episode")}
    if first is None:
        return key | dict(reason="no_pick")
    calls = jsonl(episode / "calls.jsonl")
    pick = next(call for call in calls if call["tool"] == "pi0_pick")
    events = jsonl(episode / "pro2-events.jsonl")
    last_pick = next(event for event in events if event["event"] == "primitive_end"
                     and event["name"] == "pi0_pick" and event["step"] == first["end"])
    returned = last_pick["time_unix"]
    next_motion = next((motion for motion in row["motion_calls"]
                        if motion["name"] in MOTIONS and motion["time"] > returned), None)
    next_time = next_motion["time"] if next_motion else float("inf")
    requests = [event for event in jsonl(episode.parent / "requests.jsonl")
                if event["event"] == "request_admitted" and event["time_unix"] > returned]
    segments = summarize_segments(episode, calls)
    prior = [item for item in segments if item["end"] <= pick["started_at"]]
    new = [item for item in segments if returned <= item["start"] < next_time
           and item["frame_step"] == first["end"] - 1 and item["end"] <= next_time]
    pairs = []
    for after in new:
        if not after["query"]:
            continue
        before = next((item for item in reversed(prior) if item["query"] == after["query"]
                       and item["camera"] == after["camera"]), None)
        if before is not None and before["frame_step"] is not None and before["frame_step"] < after["frame_step"]:
            pairs.append(dict(before=before, after=after,
                              available_to_next_motion=next_motion is not None,
                              planning_requests_after_mask=[req["index"] for req in requests
                                                            if after["end"] <= req["time_unix"] < next_time]))
    return key | dict(pick_start=first["start"], pick_end=first["end"],
                      pick_native_success=(pick.get("summary") or {}).get("success"),
                      before_segment=prior, current_segment_before_motion=new,
                      current_segment_before_first_request=[item["index"] for item in new
                                                           if requests and item["end"] <= requests[0]["time_unix"]],
                      same_query_pairs=pairs,
                      next_existing_request=requests[0]["index"] if requests else None,
                      next_motion=next_motion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [audit(row) for row in jsonl(args.timeline) if "episode_id" in row]
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(Counter(
        episodes=len(rows),
        before=sum(bool(r.get("before_segment")) for r in rows),
        after=sum(bool(r.get("current_segment_before_motion")) for r in rows),
        before_first_request=sum(bool(r.get("current_segment_before_first_request")) for r in rows),
        exact_query_pairs=sum(bool(r.get("same_query_pairs")) for r in rows),
        same_query_pairs_with_request=sum(any(p["planning_requests_after_mask"] for p in r.get("same_query_pairs", []))
                                         for r in rows),
    ))


if __name__ == "__main__":
    main()
