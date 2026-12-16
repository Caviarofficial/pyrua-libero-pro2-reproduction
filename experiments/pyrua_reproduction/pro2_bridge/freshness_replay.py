"""Evaluate the independent cancellation rule on the seven archived screen flips."""

import argparse
import json
from pathlib import Path

from .freshness_bridge import capture_clock, capture_streams, new_guard


def replay(events):
    configuration = next(row for row in events if row["event"] == "episode_configuration")
    streams = capture_streams(configuration["native_policy_inputs"])
    observations = [row for row in events if row["event"] == "observation"]
    final_step = observations[-1]["step"]
    if [row["step"] for row in observations] != list(range(final_step + 1)):
        raise ValueError("Incomplete or unordered observation archive")
    captures = [row.get("frames", {}) for row in observations]

    # Only score after replay. The decision code sees the same stamps as the client.
    last_audit = observations[-1].get("audit") or {}
    freezes = [item["step"] for item in last_audit.get("events", []) if item["event"] == "frame_freeze"]
    duration = last_audit.get("event_duration_steps") or 0
    labelled = {step for start in freezes for step in range(start + 1, start + duration + 1)
                if step <= final_step}

    guard = new_guard(streams)
    expired, unknown = set(), set()
    for step, samples in enumerate(captures):
        now = capture_clock(step)
        guard.observe(now, samples)
        evidence = guard.check(now, samples, before_first_action=True)
        if evidence.expired:
            expired.add(step)
        if evidence.unknown:
            unknown.add(step)

    chunks = cancels = observed_checks = 0
    cancellations = []
    boundaries = [row for row in events if row["event"] in {
        "vla_action_bounds", "primitive_end", "official_outcome", "official_nonterminal_stop"}]
    for index, row in enumerate(boundaries):
        if row["event"] != "vla_action_bounds":
            continue
        step = row["step"]
        if step >= final_step:
            continue
        chunks += 1
        size = row["chunk_length"]
        end = min(step + size, final_step, boundaries[index + 1].get("step", final_step))
        guard = new_guard(streams)
        proposal = captures[step]
        for candidate_step in range(step, end):
            now = capture_clock(candidate_step)
            guard.observe(now, captures[candidate_step])
            observed_checks += 1
            evidence = guard.check(now, proposal, before_first_action=(candidate_step == step))
            if evidence.expired:
                cancels += 1
                cancellations.append(dict(step=candidate_step, chunk_step=step, submitted=candidate_step-step,
                                          unsent=size-(candidate_step-step), streams=evidence.expired,
                                          within_official_freeze=candidate_step in labelled))
                break

    return dict(observations=len(observations), covered_observations=len(observations)-len(unknown),
                unknown_capture_steps=sorted(unknown), expired_capture_steps=sorted(expired),
                official_freeze_steps=sorted(labelled), missed_freeze_steps=sorted(labelled-expired),
                unlabelled_expiry_steps=sorted(expired-labelled),
                chunks=chunks, replayed_pre_send_checks=observed_checks, cancelled_chunks=cancels,
                cancellations=cancellations, unlabelled_cancellations=sum(
                    not item["within_official_freeze"] for item in cancellations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score = json.loads(args.score.read_text())
    comparison = score["historical_pairs_with_fresh_checks_substituted"]["comparisons"]
    findings = []
    for row in comparison:
        if row["frozen_success"] == row["candidate_success"]:
            continue
        condition = row["condition_id"]
        logs = sorted((args.episodes / condition / "combined").glob("attempt-*/episode/pro2-events.jsonl"))
        matching = []
        expected_id = score["registered_results"][condition + "/combined"]["episode_id"]
        for log in logs:
            with log.open() as stream:
                events = [json.loads(line) for line in stream]
            if any(item.get("episode_id") == expected_id for item in events if item["event"] == "official_outcome"):
                matching.append((log, events))
        if len(matching) != 1:
            raise ValueError(f"Cannot uniquely match registered episode {expected_id}")
        log, events = matching[0]
        findings.append({"condition": condition, "source": str(log), "frozen_success": row["frozen_success"],
                         "abc_success": row["candidate_success"], **replay(events)})
    if len(findings) != 7:
        raise ValueError("Expected the four regressions and three rescues from the registered screen")
    args.output.write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
