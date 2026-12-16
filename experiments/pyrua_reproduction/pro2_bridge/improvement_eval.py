"""Score completed candidate pairs using official episode and token receipts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from ..v2.accounting import call_cost


def json_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def manipulation_receipts(observations):
    start = observations[0]
    targets = {parts[1] for goal in start.get("goal_predicate_progress", [])
               if (parts := goal["predicate"].split(":"))[0] in {"in", "on"}}
    target = next(iter(targets)) if len(targets) == 1 else None
    start_motion = (start.get("audit") or {}).get("motion") or {}
    initial = start_motion.get("objects", {}).get(target)
    trigger = None
    stable = None
    first_open = None
    first_release = None
    run = 0
    observed_motion = 0
    for obs in observations:
        audit = obs.get("audit") or {}
        if trigger is None and audit.get("trigger_step") is not None:
            trigger = audit["trigger_step"]
        motion = audit.get("motion") or {}
        item = motion.get("objects", {}).get(target)
        if item is None or initial is None:
            continue
        observed_motion += 1
        step = obs["step"]
        contact = item["bilateral_gripper_contact"]
        if stable is None:
            run = run + 1 if contact and item["xyz"][2] >= initial["xyz"][2] + .02 else 0
            if run >= 3:
                stable = step - 2
            continue
        command = motion.get("gripper_command")
        if first_open is None and command is not None and command < 0:
            first_open = step
        if first_release is None and not contact:
            first_release = dict(step=step, xyz=item["xyz"],
                                 observed_opening_preceded=first_open is not None)
    return dict(target=target, observed_target_steps=observed_motion, trigger_step=trigger,
                first_stable_lift=stable, first_open_command_after_lift=first_open,
                first_loss_after_lift=first_release,
                final_subgoals=observations[-1].get("goal_predicate_progress"))


def release_interventions(events, observations, target):
    """Join candidate decisions to the visible jaw state and official contact outcome."""
    decisions = []
    for event in events:
        if event["event"] not in {"candidate_basket_resegmented", "candidate_withheld_action",
                                  "candidate_replanned"}:
            continue
        step = event["step"]
        before = (observations[step].get("audit") or {}).get("motion") or {}
        after = ((observations[step + 1].get("audit") or {}).get("motion") or {}
                 if step + 1 < len(observations) else {})
        target_before = before.get("objects", {}).get(target) or {}
        target_after = after.get("objects", {}).get(target) or {}
        command = after.get("gripper_command")
        aperture = [motion.get("gripper_qpos") for motion in (before, after)]
        change = None
        if all(qpos is not None and len(qpos) == 2 for qpos in aperture):
            change = abs(aperture[1][0] - aperture[1][1]) - abs(aperture[0][0] - aperture[0][1])
        decisions.append(dict(
            event=event["event"], step=step, reason=event.get("reason"),
            changed_fraction=event.get("changed_fraction"), goal_revision=event.get("goal_revision"),
            next_official_observation_has_open_command=command < 0 if command is not None else None,
            target_contact_before=target_before.get("bilateral_gripper_contact"),
            target_contact_after_next_step=target_after.get("bilateral_gripper_contact"),
            next_step_aperture_change_m=change,
        ))
    return decisions


def recovery_at_opening_blocks(events, observations, admitted, cost_by_index):
    """Measure the planner and perception work before a blocked step advances."""
    by_step = defaultdict(list)
    for event in events:
        if event["event"] == "candidate_withheld_action":
            by_step[event["step"]].append(event)
    tools_to_count = {"artifact", "view_env_state", "segment", "back_project", "region_center"}
    result = []
    for step, blocks in by_step.items():
        first = blocks[0]["time_unix"]
        following = observations[step + 1] if step + 1 < len(observations) else None
        end = following["time_unix"] if following else events[-1]["time_unix"]
        indices = [r["index"] for r in admitted if first <= r["time_unix"] < end]
        perception = Counter(e["name"] for e in events
                             if e["event"] == "primitive_start" and e["step"] == step
                             and first <= e["time_unix"] < end and e["name"] in tools_to_count)
        result.append(dict(
            step=step, reasons=[event["reason"] for event in blocks],
            next_official_step=following["step"] if following else None,
            seconds_until_next_step_or_close=round(end - first, 3),
            perception_tool_calls=dict(perception), planner_request_indices=indices,
            planner_requests=len(indices),
            input_tokens=sum(cost_by_index[i]["input_tokens"] for i in indices),
            cached_input_tokens=sum(cost_by_index[i]["cached_input_tokens"] for i in indices),
            output_tokens=sum(cost_by_index[i]["output_tokens"] for i in indices),
            estimated_paper_usd=sum(cost_by_index[i]["estimated_paper_usd"] for i in indices),
        ))
    return result


def accepted_usage(folder, row):
    transport = json.loads((folder / "transport-report.json").read_text())
    if not transport["transport_passed"] or transport["outer_watchdog_fired"]:
        raise ValueError(f"Incomplete transport: {row['id']}")
    events = json_rows(folder / "episode/pro2-events.jsonl")
    boot, = (e for e in events if e["event"] == "episode_configuration")
    if (boot["suite"], boot["task_id"], boot["seed"], boot["init_state_id"], boot["variant"],
        boot["max_steps"], boot["prefix_steps"]) != (
            row["suite"], row["base_task_id"], row["seed"], row["init_state_id"], row["case_id"],
            row["max_steps"], row["prefix_steps"]):
        raise ValueError(f"Episode configuration does not match the frozen schedule: {row['id']}")
    active = [event for event in events if event["event"] == "candidate_policy_enabled"]
    shadow = [event for event in events if event["event"] == "candidate_monitor_enabled"]
    if row["arm"] == "frozen":
        if active or shadow:
            raise ValueError(f"Candidate flags in frozen arm: {row['id']}")
    elif len(active) != 1 or active[0].get("arm") != row["arm"]:
        raise ValueError(f"Active intervention proof missing for the assigned candidate: {row['id']}")
    end, = (e for e in events if e["event"] in {"official_outcome", "official_nonterminal_stop"})
    obs = [e for e in events if e["event"] == "observation"]
    if [e["step"] for e in obs] != list(range(end["step_count"] + 1)):
        raise ValueError(f"Incomplete official step chain: {row['id']}")
    if end["event"] == "official_outcome" and end["last_request_id"] != obs[-1]["request_id"]:
        raise ValueError(f"Official terminal receipt mismatch: {row['id']}")
    if end["step_count"] > row["max_steps"] or end["success"] and (
            end["event"] != "official_outcome" or not end["terminated"]):
        raise ValueError(f"Invalid reported episode outcome: {row['id']}")
    requests = json_rows(folder / "requests.jsonl")
    admitted = [r for r in requests if r["event"] == "request_admitted"]
    receipts = [r for r in requests if r["event"] == "response_completed"]
    if not 0 < len(receipts) == len(admitted) == transport["completed_receipts"] <= row["model_request_limit"]:
        raise ValueError(f"Invalid planner call count: {row['id']}")
    admit_time = {request["index"]: request["time_unix"] for request in admitted}
    if (len({r["response_id"] for r in receipts}) != len(receipts)
            or len(admit_time) != len(admitted)
            or set(admit_time) != {r["index"] for r in receipts}):
        raise ValueError(f"Duplicate or orphaned planner receipt: {row['id']}")
    costs = [call_cost(r.get("usage")) for r in receipts]
    if not all(c["complete"] for c in costs):
        raise ValueError(f"Missing actual token counters: {row['id']}")
    metrics = ("input_tokens", "cached_input_tokens", "output_tokens", "estimated_paper_usd")
    success_time = next((item["time_unix"] for item in obs
                         if item.get("success") is True and item.get("terminated") is True), None)
    if end["success"] and success_time is None:
        raise ValueError(f"No successful step for the official terminal result: {row['id']}")
    cleanup = [cost for receipt, cost in zip(receipts, costs, strict=True)
               if success_time is not None and admit_time[receipt["index"]] >= success_time]
    cleanup_metrics = {key: sum(x[key] for x in cleanup) for key in metrics}
    overhead = next((e for e in events if e["event"] == "candidate_monitor_summary"), {})
    video = folder / "episode/episode.mp4"
    manipulation = manipulation_receipts(obs)
    freeze_recoveries = [e for e in events if e["event"] == "candidate_vla_chunk_discarded"]
    return dict(success=end["success"], steps=end["step_count"], episode_id=end["episode_id"],
                session_id=end["session_id"],
                stop=("success" if end["success"] else
                      "truncated" if end.get("truncated") else "planner_stop"),
                initial=obs[0]["reproducibility"]["initial_state_fingerprint"],
                requests=len(receipts),
                vla_requests=sum(e["event"] == "vla_action_bounds" for e in events),
                extra_grasp_segments=overhead.get("grasp_segment_calls", 0),
                extra_basket_segments=overhead.get("basket_segment_calls", 0),
                freeze_recovery=dict(chunks=len(freeze_recoveries),
                                     discarded_actions=sum(e["discarded"] for e in freeze_recoveries),
                                     hold_steps=sum(e["hold_steps"] for e in freeze_recoveries),
                                     both_views_recovered=sum(e["both_views_recovered"] for e in freeze_recoveries)),
                manipulation=manipulation,
                release_interventions=(release_interventions(events, obs, manipulation["target"])
                                       if row["arm"] in {"placement_only", "combined"} else []),
                blocked_release_recovery=(recovery_at_opening_blocks(
                    events, obs, admitted,
                    {receipt["index"]: cost for receipt, cost in zip(receipts, costs, strict=True)})
                    if row["arm"] in {"placement_only", "combined"} else []),
                video=str(video) if video.is_file() else None,
                post_success={"requests": len(cleanup), **cleanup_metrics},
                through_success_or_stop={"requests": len(receipts) - len(cleanup),
                    **{key: sum(x[key] for x in costs) - cleanup_metrics[key] for key in metrics}},
                candidate_events=[e for e in events
                    if e["event"].startswith(("candidate_", "grasp_phase", "placement_shadow_"))],
                **{key: sum(x[key] for x in costs) for key in metrics})


def compare_action_prefix(frozen, candidate):
    shared = 0
    for left, right in zip(frozen, candidate):
        if left != right:
            return dict(shared_actions=shared, first_different_submitted_action_index=shared)
        shared += 1
    return dict(shared_actions=shared, first_different_submitted_action_index=None)


def summarize(stage, attempts, chains=None):
    groups = defaultdict(dict)
    conditions = {row["condition_id"]: row for row in stage}
    used = set()
    pending = []
    for row in stage:
        record = attempts.get(row["id"])
        if record is None:
            pending.append(row["id"])
            continue
        if record["episode_id"] in used:
            raise ValueError("An official episode was assigned to multiple arms")
        used.add(record["episode_id"])
        groups[row["condition_id"]][row["arm"]] = record
    metrics = ("requests", "input_tokens", "cached_input_tokens", "output_tokens", "estimated_paper_usd")
    runtime = ("steps", "vla_requests", "extra_grasp_segments", "extra_basket_segments")
    by_arm = defaultdict(list)
    pairs = []
    for cond, pair in groups.items():
        if len(pair) < 2:
            continue
        if "frozen" not in pair:
            raise ValueError("Missing frozen pair identity")
        base = pair["frozen"]
        candidate_name, = pair.keys() - {"frozen"}
        cand = pair[candidate_name]
        if base["initial"] != cand["initial"]:
            raise ValueError(f"Official initial states differed: {cond}")
        action_prefix = (compare_action_prefix(chains[base["session_id"]], chains[cand["session_id"]])
                         if chains is not None else None)
        pairs.append({"condition_id": cond, "frozen_success": base["success"],
                      "candidate_success": cand["success"],
                      "submitted_action_prefix": action_prefix,
                      "suite": conditions[cond]["suite"], "task": conditions[cond]["base_task_id"],
                      "seed": conditions[cond]["seed"], "init": conditions[cond]["init_state_id"],
                      "case": conditions[cond]["case_id"],
                      "first_stable_lift": {"frozen": base["manipulation"]["first_stable_lift"],
                                            "candidate": cand["manipulation"]["first_stable_lift"]},
                      "candidate_withheld_actions": sum(
                          event["event"] == "candidate_withheld_action" for event in cand["candidate_events"]),
                      "candidate_opening_blocks": sum(
                          event["event"] == "candidate_withheld_action"
                          for event in cand["release_interventions"]),
                      "candidate_loss_video": cand["video"] if base["success"] and not cand["success"] else None,
                      "candidate_minus_frozen": {m: cand[m] - base[m] for m in metrics + runtime}})
        for arm, values in pair.items():
            by_arm[arm].append(values)
    totals = {}
    for arm, rows in by_arm.items():
        successes = sum(row["success"] for row in rows)
        sums = {m: sum(row[m] for row in rows) for m in metrics + runtime}
        cleanup = {m: sum(row["post_success"][m] for row in rows) for m in metrics}
        totals[arm] = dict(episodes=len(rows), successes=successes, **sums,
                           post_success=cleanup,
                           through_success_or_stop={m: sums[m] - cleanup[m] for m in metrics},
                           estimated_paper_usd_per_assigned_episode=(
                               sums["estimated_paper_usd"] / len(rows)),
                           estimated_paper_usd_per_success=(
                               sums["estimated_paper_usd"] / successes if successes else None))
    blocks = defaultdict(dict)
    for pair in pairs:
        identity = tuple(pair[key] for key in ("suite", "task", "seed", "init"))
        blocks[identity][pair["case"]] = pair
    comparisons = []
    for (suite, task, seed, init), by_case in blocks.items():
        if "BASE" not in by_case:
            continue
        baseline = by_case["BASE"]
        for case, disturbed in by_case.items():
            if case == "BASE":
                continue
            frozen = int(disturbed["frozen_success"]) - int(baseline["frozen_success"])
            candidate = int(disturbed["candidate_success"]) - int(baseline["candidate_success"])
            comparisons.append(dict(suite=suite, task=task, seed=seed, init=init, case=case,
                                    frozen_disturbance_change=frozen,
                                    candidate_disturbance_change=candidate,
                                    reduction_in_disturbance_penalty=candidate - frozen))
    return dict(planned=len(stage), registered=len(stage)-len(pending),
                pending=pending, paired=len(pairs), paired_totals=totals, comparisons=pairs,
                complete_base_disturbance_blocks=comparisons,
                false_to_true=sum(not x["frozen_success"] and x["candidate_success"] for x in pairs),
                true_to_false=sum(x["frozen_success"] and not x["candidate_success"] for x in pairs))


def read_ledgers(schedule_path, paths):
    schedule_hash = sha256(schedule_path.read_bytes()).hexdigest()
    entries = {}
    for path in paths:
        ledger = json.loads(path.read_text())
        if ledger["plan_sha256"] != schedule_hash:
            raise ValueError(f"Ledger does not match the registered schedule: {path}")
        for key, row in ledger["rows"].items():
            if key in entries or row["id"] != key:
                raise ValueError(f"Duplicate or mismatched ledger row: {key}")
            entries[key] = row
    return entries


def read_action_chains(results, server_logs):
    runs = {result["session_id"]: result for result in results.values()}
    events = defaultdict(list)
    for path in server_logs:
        with path.open() as stream:
            for line in stream:
                if not line.startswith("{") or not line.endswith("\n"):
                    continue
                event = json.loads(line)
                if event.get("event") == "step_committed" and event["session_id"] in runs:
                    events[event["session_id"]].append(event)
    chains = {}
    for session, result in runs.items():
        trace = events[session]
        if ([e["expected_step_index"] for e in trace] != list(range(result["steps"]))
                or any(e["episode_id"] != result["episode_id"] for e in trace)):
            raise ValueError(f"Missing or reordered official action receipts for session {session}")
        chains[session] = [e["action_sha256"] for e in trace]
    return chains


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("schedule", type=Path)
    p.add_argument("attempts", type=Path, nargs="?",
                   help="JSON mapping allocated row ID to selected episode folder")
    p.add_argument("output", type=Path)
    p.add_argument("--ledger", action="append", type=Path, default=[],
                   help="Official queue ledger tied to the same schedule, repeat for other stages")
    p.add_argument("--server-audit", action="append", type=Path, default=[],
                   help="Official HTTP log supplying the submitted action chain")
    args = p.parse_args()
    schedule = json.loads(args.schedule.read_text())
    if bool(args.ledger) == bool(args.attempts):
        p.error("Provide either an attempts map or at least one official queue ledger")
    ledgers = read_ledgers(args.schedule, args.ledger)
    folders = ({key: row["out_dir"] for key, row in ledgers.items()} if args.ledger else
               json.loads(args.attempts.read_text()))
    stages = {key: schedule[key] for key in ("grasp", "placement") if key in schedule}
    if not stages:
        stages["combined"] = schedule["runs"]
    known = {r["id"]: r for rows in stages.values() for r in rows}
    if not folders.keys() <= known.keys():
        raise ValueError("Attempts include a row outside the frozen schedule")
    accepted = {row: accepted_usage(Path(folder), known[row]) for row, folder in folders.items()}
    for key, entry in ledgers.items():
        score = accepted[key]
        if (score["episode_id"], score["success"], score["steps"], score["requests"], score["initial"]) != (
                entry["receipt"]["episode_id"], entry["success"], entry["steps"],
                entry["calls"], entry["initial_state"]):
            raise ValueError(f"Raw protocol receipts disagree with the registered ledger: {key}")
    chains = read_action_chains(accepted, args.server_audit) if args.server_audit else None
    output = {stage: summarize(rows, accepted, chains) for stage, rows in stages.items()}
    output["registered_results"] = accepted
    pending = args.output.with_suffix(args.output.suffix + ".pending")
    pending.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
