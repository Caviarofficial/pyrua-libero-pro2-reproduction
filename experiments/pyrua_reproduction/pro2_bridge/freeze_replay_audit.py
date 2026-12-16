"""Evaluate a policy-visible frozen-image detector on archived official episodes."""

import argparse
from collections import Counter
import json
from math import dist
from pathlib import Path

from .sensor_pause import CameraFreezePause


WRIST = "robot0_eye_in_hand_policy_image"
FIXED = "agentview_policy_image"
METHODS = {
    "repeated_wrist": (WRIST,),
    "wrist_with_motion": (WRIST,),
    "dual_with_motion": (FIXED, WRIST),
}


def windows(samples, method, *, minimum_repeats=3, minimum_motion_m=.003):
    """Return contiguous alert windows from exact image equality and EEF translation."""
    keys = METHODS[method]
    previous_images = None
    previous_step = None
    pos_start = None
    repeats = 0
    history = []
    for sample in samples:
        step, images, position = sample
        image_pair = tuple(images.get(key) for key in keys)
        if None in image_pair or position is None:
            previous_images = previous_step = None
            continue
        if previous_step is None or step != previous_step + 1 or image_pair != previous_images:
            repeats = 0
            pos_start = position
        else:
            repeats += 1
        if repeats >= minimum_repeats and (
            method == "repeated_wrist" or dist(pos_start, position) >= minimum_motion_m
        ):
            if history and history[-1][1] == step - 1:
                history[-1][1] = step
            else:
                history.append([step, step])
        previous_images, previous_step = image_pair, step
    return history


def chunk_opportunity(items, decision_step):
    """Count exactly the actions observed in the remainder of an active VLA chunk."""
    enclosing = None
    active_start = None
    for item in items:
        event, step = item["event"], item.get("step")
        if event == "primitive_start":
            enclosing = item["name"]
            active_start = None
        elif event == "vla_action_bounds":
            if active_start is not None and active_start["step"] < decision_step < step:
                break
            active_start = item
            if step == decision_step:
                return dict(primitive=enclosing, unsent_in_active_chunk=0, at_chunk_boundary=True)
        elif event == "primitive_end":
            if active_start is not None and active_start["step"] < decision_step <= step:
                break
            enclosing = None
            active_start = None
    else:
        return None
    # Later observation history is consulted only for scoring the opportunity.
    chunk_end = min(step, active_start["step"] + active_start["chunk_length"])
    return dict(primitive=enclosing, unsent_in_active_chunk=max(0, chunk_end - decision_step),
                at_chunk_boundary=decision_step == chunk_end)


def replay_pause(samples, *, simulate_stationary_hold):
    tracker = CameraFreezePause()
    latched = []
    cleared = []
    hold_position = None
    for step, images, position in samples:
        phase = tracker.observe(step, (images.get(FIXED), images.get(WRIST)),
                                hold_position if hold_position is not None else position)
        if phase == "freeze_detected_during_motion":
            latched.append(step)
            if simulate_stationary_hold:
                hold_position = position
        elif phase == "both_views_changed":
            cleared.append(step)
            hold_position = None
    return dict(latched=latched, cleared=cleared, held_at_episode_end=tracker.paused)


def evaluate(row):
    source = Path(row["archive_directory"]) / "pro2-events.jsonl"
    items = [json.loads(line) for line in source.read_text().splitlines()]
    observations = [item for item in items if item["event"] == "observation"]
    samples = [
        (item["step"], item.get("images", {}), item.get("eef_pos"))
        for item in observations
    ]
    steps = [step for step, _, _ in samples]
    if steps != list(range(int(row["steps"]) + 1)):
        raise ValueError(f"Official observation chain missing or reordered: {source}")
    complete = all(pos is not None and FIXED in images and WRIST in images
                   for _, images, pos in samples)
    # Freeze annotations only enter the scorer, never the detector above.
    frozen = {
        item["step"] for item in observations
        if item["step"] > 0 and
        item.get("frames", {}).get("agentview_policy_calibration_depth", item["step"] - 1)
        < item["step"] - 1 and row["case_id"] == "D10"
    }
    estimates = {}
    for method in METHODS:
        alerts = windows(samples, method)
        overlap = [s for start, end in alerts for s in range(start, end + 1) if s in frozen]
        estimates[method] = dict(
            windows=alerts,
            first_true=min(overlap, default=None),
            delay_steps=min(overlap) - min(frozen) if overlap else None,
            false_windows=sum(not any(s in frozen for s in range(start, end + 1))
                              for start, end in alerts),
            false_steps=sum(s not in frozen for start, end in alerts for s in range(start, end + 1)),
        )
    decision = estimates["dual_with_motion"]["first_true"]
    held_pause = replay_pause(samples, simulate_stationary_hold=True)
    replan_during_frozen_hold = [
        item["step"] for item in items
        if item["event"] == "vla_action_bounds"
        and decision is not None and decision <= item["step"] <= max(frozen)
    ]
    stationary = None
    if frozen and complete:
        first, last = min(frozen), max(frozen)
        position = samples[first - 1][2]
        static_samples = [(step, image, position) for step, image, _ in samples[first-1:last+1]]
        stationary = {method: bool(windows(static_samples, method)) for method in METHODS}
    return dict(
        episode_id=row["episode_id"],
        suite=row["suite"],
        task=int(row["base_task_id"]),
        seed=int(row["seed"]),
        case=row["case_id"],
        split=("development" if row["suite"] == "libero_10"
               and int(row["base_task_id"]) in {2, 3, 8} else "other_archived_tasks"),
        complete=complete,
        first_frozen=min(frozen, default=None),
        last_frozen=max(frozen, default=None),
        official_frozen_steps=len(frozen),
        estimates=estimates,
        stationary_counterfactual_alerted=stationary,
        pause_on_observed_motion=replay_pause(samples, simulate_stationary_hold=False),
        pause_with_simulated_stationary_hold=held_pause,
        observed_vla_calls_while_pause_would_be_active=replan_during_frozen_hold,
        first_detection_vla_opportunity=(
            chunk_opportunity(items, decision) if decision is not None else None),
    )


def summarize(rows):
    counts = {}
    for split in ("development", "other_archived_tasks"):
        block = [item for item in rows if item["split"] == split and item["complete"]]
        methods = {}
        for method in METHODS:
            pairs = [(row, row["estimates"][method]) for row in block]
            delays = sorted(result["delay_steps"] for _, result in pairs
                            if result["delay_steps"] is not None)
            methods[method] = dict(
                detected=len(delays), missed=sum(bool(row["official_frozen_steps"])
                                                  for row in block) - len(delays),
                delays=delays,
                episodes_with_false_windows=sum(result["false_windows"] > 0 for _, result in pairs),
                false_windows=sum(result["false_windows"] for _, result in pairs),
                false_steps=sum(result["false_steps"] for _, result in pairs),
                stationary_counterfactual_alerts=sum(
                    row["stationary_counterfactual_alerted"][method]
                    for row in block if row["stationary_counterfactual_alerted"] is not None
                ),
            )
        counts[split] = dict(episodes=len(block), conditions=dict(Counter(row["case"] for row in block)),
                             triggered=sum(bool(row["official_frozen_steps"]) for row in block),
                             methods=methods)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = [evaluate(row) for row in json.loads(args.archive.read_text())["rows"]]
    args.output.write_text(json.dumps(
        dict(method_parameters={"minimum_repeats": 3, "minimum_motion_m": .003},
             summary=summarize(rows), rows=rows),
        ensure_ascii=False, indent=2,
    ) + "\n")


if __name__ == "__main__":
    main()
