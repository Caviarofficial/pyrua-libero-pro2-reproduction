"""Find archived before/after visual references eligible for identity review."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .grasp_archive import jsonl


def bindings(row):
    episode = Path(row["episode"])
    calls = {call["index"]: call for call in jsonl(episode / "calls.jsonl")}
    admissions = [event for event in jsonl(episode.parent / "requests.jsonl")
                  if event["event"] == "request_admitted"]
    packet_cache = {}
    series = defaultdict(list)
    for geo in row["geometry_outputs"]:
        args = geo["arguments"]
        prompt, camera, state = args.get("prompt"), args.get("camera"), geo["state_index"]
        if geo["tool"] != "segment" or not prompt or camera not in {"agentview", "wrist"} or state is None:
            continue
        key = camera, state
        if key not in packet_cache:
            meta = episode / f"{camera}_metadata.json" / f"{state:02d}.json"
            packet_cache[key] = json.loads(meta.read_text()).get("frame_step") if meta.is_file() else None
        call = calls[geo["index"]]
        series[camera, prompt].append({"call": geo["index"], "state": state, "xyz": geo["xyz"],
                                      "source_step": packet_cache[key], "start": call["started_at"],
                                      "end": call["started_at"] + call["elapsed_s"],
                                      "image": f"{camera}_high.png/{state:02d}.png"})

    pairs = []
    for (camera, prompt), samples in series.items():
        for before, after in zip(samples, samples[1:]):
            sources = before["source_step"], after["source_step"]
            if None in sources or sources[0] >= sources[1] or before["xyz"] is None or after["xyz"] is None:
                continue
            intervening = [motion for motion in row["motion_calls"] if before["end"] <= motion["time"] < after["start"]]
            if not intervening:
                continue
            next_motion = next((motion for motion in row["motion_calls"] if motion["time"] >= after["end"]), None)
            between = [event["index"] for event in admissions if event["time_unix"] >= after["end"]
                       and (next_motion is None or event["time_unix"] < next_motion["time"])]
            pairs.append({"camera": camera, "query": prompt, "before": before, "after": after,
                          "motions": [{"name": motion["name"], "start": motion["start"], "end": motion["end"]}
                                      for motion in intervening],
                          "next_motion_start": next_motion["start"] if next_motion else None,
                          "planning_requests_before_next_motion": between if next_motion else None,
                          "identity": "unverified_same_query_does_not_prove_same_instance",
                          "effect": "unknown"})
    return {key: row[key] for key in ("episode_id", "episode", "suite", "task", "seed", "variant", "success")} | {
        "text_measurements": sum(map(len, series.values())), "review_pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [bindings(row) for row in jsonl(args.timeline) if "episode_id" in row]
    if len(rows) != 132 or len({row["episode_id"] for row in rows}) != 132:
        raise ValueError("Expected 132 frozen episodes")
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(Counter(episodes=len(rows), text_measurements=sum(row["text_measurements"] for row in rows),
                  pairs=sum(len(row["review_pairs"]) for row in rows),
                  episodes_with_pairs=sum(bool(row["review_pairs"]) for row in rows)))


if __name__ == "__main__":
    main()
