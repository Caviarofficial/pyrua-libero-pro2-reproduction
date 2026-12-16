"""Inventory the formal archives before attempting a visual grasp replay."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def archived_frames(episode, camera):
    """Return source indices with a saved RGB, depth, and calibration triplet."""
    metadata = episode / f"{camera}_metadata.json"
    answer = {}
    for path in metadata.glob("*.json"):
        index = path.stem
        rgb = episode / f"{camera}.png" / f"{index}.png"
        depth = episode / f"{camera}_depth.npz" / f"{index}.npz"
        if rgb.is_file() and depth.is_file():
            source = load(path).get("frame_step")
            if source is not None:
                answer.setdefault(source, []).append(index)
    return answer


def judge_pick(observations, start, end, target):
    """Offline label. Never pass these simulator fields into the observer."""
    if target is None:
        return {"label": "unknown_target"}
    baseline = observations[0]["audit"].get("motion", {}).get("objects", {}).get(target)
    if baseline is None:
        return {"label": "missing_contact_audit"}
    height = baseline["xyz"][2]
    window = []
    for step in range(start + 1, end + 1):
        obj = observations[step]["audit"].get("motion", {}).get("objects", {}).get(target)
        if obj is None:
            return {"label": "missing_contact_audit"}
        window.append((obj["bilateral_gripper_contact"], obj["xyz"][2] >= height + .02))
    if not window:
        return {"label": "empty_window"}
    stable = [start + n - 1 for n in range(2, len(window))
              if all(contact and lifted for contact, lifted in window[n-2:n+1])]
    # A grasp that was lost before the primitive returned cannot authorize transport.
    if len(window) >= 3 and all(contact and lift for contact, lift in window[-3:]):
        label = "held_at_return"
    elif not window[-1][0]:
        label = "lost_at_return" if stable else "not_held_at_return"
    else:
        label = "contact_without_stable_lift"
    return {"label": label, "first_stable_lift_step": stable[0] if stable else None,
            "terminal_bilateral_contact": window[-1][0]}


def placement_windows(events, observations, target):
    """Inventory opening requests and observed loss after actual holding."""
    open_requests = []
    for e in events:
        if e["event"] != "primitive_start":
            continue
        channel, params = e["name"], e["arguments"]
        explicit = channel == "release"
        implicit = channel in {"move_to", "move_pose", "set_gripper", "rotate_wrist",
                               "rotate_pitch"} and params.get("gripper", 0.) < 0
        if explicit or implicit:
            open_requests.append({"step": e["step"], "channel": channel})
    losses = []
    prior_contact = False
    audited = 0
    if target is not None:
        for step, obs in observations.items():
            item = obs["audit"].get("motion", {}).get("objects", {}).get(target)
            if item is None:
                continue
            audited += 1
            contact = item["bilateral_gripper_contact"]
            if prior_contact and not contact:
                losses.append({"step": step, "target_xyz": item["xyz"]})
            prior_contact = contact
    return {"requested_opening_calls": open_requests, "contact_audit_observations": audited,
            "loss_of_bilateral_contact": losses}


def inspect_episode(episode, receipt_id):
    if not episode.is_dir():
        return {"diagnosis": "episode_archive_unavailable"}
    events = jsonl(episode / "pro2-events.jsonl")
    if not any(e.get("episode_id") == receipt_id and e["event"].startswith("official_")
               for e in events):
        return {"diagnosis": "archived_receipt_mismatch"}
    calls = [c for c in jsonl(episode / "calls.jsonl") if c["tool"] == "pi0_pick"]
    starts = [e["step"] for e in events if e["event"] == "primitive_start" and e["name"] == "pi0_pick"]
    ends = [e["step"] for e in events if e["event"] == "primitive_end" and e["name"] == "pi0_pick"]
    if len(starts) != len(ends) or len(starts) != len(calls):
        raise ValueError(f"Unaligned calls: {episode}")
    frames = {camera: archived_frames(episode, camera) for camera in ("agentview", "wrist")}
    observations = {e["step"]: e for e in events if e["event"] == "observation"}
    first_obs = observations[0]
    goals = first_obs.get("goal_predicate_progress", [])
    direct_targets = {predicate.split(":")[1] for g in goals
                      if (predicate := g["predicate"]).split(":")[0] in {"in", "on"}}
    target = next(iter(direct_targets)) if len(direct_targets) == 1 else None
    camera_keys = {"agentview": "agentview_calibration_depth",
                   "wrist": "robot0_eye_in_hand_calibration_depth"}
    states = {f"{row['step_idx']:02d}": row["state"]
              for row in load(episode / "states.json")["steps"]}
    picks = []
    for start, end, call in zip(starts, ends, calls, strict=True):
        if call["env_steps"] != end - start:
            raise ValueError(f"Unaligned elapsed steps: {episode} call {call['index']}")
        cameras = []
        for camera, indices in frames.items():
            key = camera_keys[camera]
            before = observations[start]["frames"].get(key)
            after = observations[end]["frames"].get(key)
            if start != end and before == max(0, start - 1) and after == end - 1:
                if before != after and {before, after} <= indices.keys():
                    cameras.append(camera)
        aperture = None
        endpoint_frame = observations[end]["frames"].get(camera_keys["agentview"])
        if endpoint_frame == max(0, end - 1):
            for item in frames["agentview"].get(endpoint_frame, []):
                state = states.get(item, {})
                xyz = state.get("robot0_eef_pos")
                qpos = state.get("robot0_gripper_qpos")
                if xyz is not None and qpos is not None and len(qpos) == 2 and all(
                        abs(left - right) < 1e-6
                        for left, right in zip(xyz, observations[end]["eef_pos"], strict=True)):
                    aperture = abs(qpos[0] - qpos[1])
                    break
        picks.append({"start": start, "end": end, "call_index": call["index"],
                      "primitive_success": (call.get("summary") or {}).get("success"),
                      "exact_endpoint_rgbd": cameras,
                      "visible_return_aperture_m": aperture,
                      "single_task_target": target,
                      "audit": judge_pick(observations, start, end, target),
                      "visual_verdict": "unscored",
                      "reason": "target_masks_and_aligned_pose_require_review" if cameras
                      else "missing_exact_endpoint_rgbd"})
    return {"diagnosis": "inspected", "picks": picks,
            "placement": placement_windows(events, observations, target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal_csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--long-root", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path(__file__).resolve().parents[3]
    reports = workspace / "reports/pyrua-pro2-plan"
    sources = [
        reports / "heldout36-formal/逐回合确认.json",
        reports / "heldout24-no-model/24条正式结果机读汇总.json",
        args.archive_root / "pyrua-phase3-20261214/episodes/ledger.json",
    ]
    episodes = {}
    for source in sources:
        rows = load(source)["rows"]
        for row in rows.values() if isinstance(rows, dict) else rows:
            episodes[row["receipt"]["episode_id"]] = Path(row["out_dir"]) / "episode"
    with args.formal_csv.open() as stream:
        formal = list(csv.DictReader(stream))
    if len(formal) != 132 or len({r["episode_id"] for r in formal}) != len(formal):
        raise ValueError("Expected 132 unique formal receipts")
    rows = []
    for row in formal:
        folder = episodes.get(row["episode_id"])
        if row["batch"] == "long60":
            family = "long8-formal-first" if row["base_task_id"] == "8" else (
                "long-base142" if (row["seed"], row["case_id"]) == ("142", "BASE")
                else "long-formal-remaining")
            folder = (args.long_root / f"pro2-{family}-20261212" / f"t{row['base_task_id']}"
                      / f"s{row['seed']}" / row["case_id"] / "episode")
        result = inspect_episode(folder, row["episode_id"]) if folder is not None else {
            "diagnosis": "raw_episode_path_not_indexed"}
        rows.append({**row, **result, "archive_directory": str(folder) if folder is not None else None})
    picks = [pick for row in rows for pick in row.get("picks", [])]
    summary = {"episodes": dict(Counter(row["diagnosis"] for row in rows)),
               "picks": len(picks),
               "audit_labels": dict(Counter(p["audit"]["label"] for p in picks)),
               "successful_tool_with_no_terminal_contact": sum(
                   p["primitive_success"] is True
                   and p["audit"].get("terminal_bilateral_contact") is False for p in picks),
               "opening_requests_by_channel": dict(Counter(
                   call["channel"] for row in rows for call in
                   row.get("placement", {}).get("requested_opening_calls", []))),
               "picks_with_exact_endpoint_rgbd": sum(bool(p["exact_endpoint_rgbd"]) for p in picks)}
    args.output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
