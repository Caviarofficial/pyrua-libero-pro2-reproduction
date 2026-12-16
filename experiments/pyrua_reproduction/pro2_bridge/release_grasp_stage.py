"""Qualify the first grasp comparison from frozen Pi0.5 and official HTTP evidence."""

import argparse
import json
from pathlib import Path

from .release_placement_stage import hashfile


def consecutive_lift(steps):
    step_set = set(steps)
    return any({step, step + 1, step + 2} <= step_set for step in steps)


def read_qualification(directory, server_log):
    server = {}
    for line in server_log.read_text().splitlines():
        if line.startswith("{"):
            event = json.loads(line)
            server.setdefault(event.get("session_id"), []).append(event)
    summaries = json.loads((directory / "summary.json").read_text())
    expected = {(seed, variant) for seed in (142, 143)
                for variant in ("BASE", "D01", "D14", "S11")}
    actual = {(s["seed"], s["variant"]) for s in summaries}
    if actual != expected or len(summaries) != len(expected):
        raise ValueError("The predeclared low-level qualification is incomplete")
    results = {}
    for row in summaries:
        identity = row["seed"], row["variant"]
        log = directory / f"{identity[0]}-{identity[1]}" / "pro2-events.jsonl"
        events = list(map(json.loads, log.read_text().splitlines()))
        enabled, = (e for e in events if e["event"] == "candidate_policy_enabled")
        config, = (e for e in events if e["event"] == "episode_configuration")
        observations = [e for e in events if e["event"] == "observation"]
        stop, = (e for e in events
                 if e["event"] in {"official_nonterminal_stop", "official_outcome"})
        expected_config = ("libero_spatial", 8, identity[0], identity[0] - 142, identity[1], 220, 0)
        fields = ("suite", "task_id", "seed", "init_state_id", "variant", "max_steps", "prefix_steps")
        if tuple(config[key] for key in fields) != expected_config or enabled["arm"] != "grasp_only":
            raise ValueError(f"Wrong grasp qualification configuration: {identity}")
        if row["model_requests"] != 0 or any(e["event"] == "candidate_monitor_unavailable" for e in events):
            raise ValueError(f"Grasp qualification had a service error or planner request: {identity}")
        trace = server[stop["session_id"]]
        committed = [e for e in trace if e["event"] == "step_committed"]
        closed = [e["next_step_index"] for e in trace if e["event"] == "session_closed"]
        if (closed != [row["end"]] or stop["step_count"] != row["end"]
                or [e["step"] for e in observations] != list(range(row["end"] + 1))
                or [(e["next_step_index"], e["request_id"]) for e in committed]
                != [(e["step"], e["request_id"]) for e in observations[1:]]):
            raise ValueError(f"Incomplete official action receipts: {identity}")
        genuinely_held = consecutive_lift(row["target_lift_steps"])
        rejected = bool(row["endpoint_rejections"])
        if identity[1] in {"D01", "D14"} and row["trigger_step"] is None:
            raise ValueError(f"Dynamic disturbance did not activate: {identity}")
        if identity[1] == "D01":
            if row.get("original_or_accepted_success") and not genuinely_held:
                raise ValueError(f"False success still passes: {identity}")
            if rejected and (genuinely_held or not row.get("transport_blocked_before_submit")):
                raise ValueError(f"Grasp rejection lacks target or transport proof: {identity}")
        elif not genuinely_held or rejected or row["other_bilateral_objects"]:
            raise ValueError(f"Normal target passage is unproven: {identity}")
        results[identity] = {
            "summary": row, "episode_id": stop["episode_id"],
            "initial_state": observations[0]["reproducibility"]["initial_state_fingerprint"],
            "log": str(log.resolve()), "log_sha256": hashfile(log),
        }
    if not any(item["summary"]["endpoint_rejections"] for key, item in results.items()
               if key[1] == "D01"):
        raise ValueError("No live D01 empty-grasp interruption was exercised")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("schedule", type=Path)
    p.add_argument("physical", type=Path)
    p.add_argument("qualification", type=Path)
    p.add_argument("server_log", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    schedule = json.loads(args.schedule.read_text())
    physical = json.loads(args.physical.read_text())
    plan_hash = hashfile(args.schedule)
    if physical["schedule_sha256"] != plan_hash:
        raise ValueError("Physical evidence belongs to a different schedule")
    official = {row["id"]: row for row in physical["rows"]}
    results = read_qualification(args.qualification, args.server_log)
    rows = [row for row in schedule["runs"] if row["stage"] == 0]
    if len(rows) != 8:
        raise ValueError("Unexpected formal grasp schedule size")
    proofs = args.output.parent / "grasp-evidence"
    proofs.mkdir(parents=True, exist_ok=True)
    gate = {}
    for row in rows:
        physical_proof = official[row["id"]]
        replay = results[row["seed"], row["case_id"]]
        source = Path(physical_proof["source_evidence"])
        if (not physical_proof["physical_protocol_verified"]
                or physical_proof["evidence_sha256"] != hashfile(source)
                or physical_proof["initial_state"] != replay["initial_state"]):
            raise ValueError(f"Physical evidence or initial state changed: {row['id']}")
        artifact = proofs / (row["id"].replace("/", "-") + ".json")
        artifact.write_text(json.dumps(
            dict(row=row["id"], official_physical=json.loads(source.read_text()),
                 qualification=replay), indent=2,
        ) + "\n")
        gate[row["id"]] = dict(initial_state=replay["initial_state"],
                               evidence=str(artifact.relative_to(args.output.parent)),
                               evidence_sha256=hashfile(artifact))
        if row["arm"] == "grasp_only":
            gate[row["id"]]["active_candidate_arm"] = "grasp_only"
    args.output.write_text(json.dumps(dict(plan_sha256=plan_hash,
                                          manifest_sha256=schedule["task_manifest_sha256"],
                                          rows=gate), indent=2) + "\n")


if __name__ == "__main__":
    main()
