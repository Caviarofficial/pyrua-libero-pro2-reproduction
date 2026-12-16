"""Build the B-stage launch gate from no-model intervention and physical evidence."""

import argparse
import hashlib
import json
from pathlib import Path


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("physical", type=Path)
    parser.add_argument("false_block_gate", type=Path)
    parser.add_argument("recovery_gate", type=Path)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    schedule = json.loads(args.schedule.read_text())
    physical = json.loads(args.physical.read_text())
    if physical["schedule_sha256"] != hashfile(args.schedule):
        raise ValueError("Physical qualifications were generated for a different schedule")
    proofs = {r["id"]: r for r in physical["rows"]}
    rows = [r for r in schedule["runs"] if r["stage"] == 1]
    first_pairs = [json.loads(line) for line in args.false_block_gate.read_text().splitlines()]
    checks = {(r["task"], r["seed"], r["variant"]): r for r in first_pairs
              if r["event"] == "active_gate_receipt"}
    recoveries = {r["case"]: r for r in json.loads(args.recovery_gate.read_text())}
    server_events = [json.loads(line) for line in args.server_log.read_text().splitlines()
                     if line.startswith("{")]
    for row in checks.values():
        events = [e for e in server_events if e.get("session_id") == row["session_id"]]
        committed = [e["next_step_index"] for e in events if e["event"] == "step_committed"]
        closed = [e["next_step_index"] for e in events if e["event"] == "session_closed"]
        if committed != list(range(1, row["step"] + 1)) or closed != [row["step"]]:
            raise ValueError(f"Fixture action chain or close receipt mismatch: {row['session_id']}")
    gate = {}
    for row in rows:
        task, seed, variant = row["base_task_id"], row["seed"], row["case_id"]
        physical_proof = proofs[row["id"]]
        proof = checks.get((task, seed, variant))
        recovery = recoveries.get(f"Object{task}/{seed}")
        if (proof is None or not proof["passed"] or not proof["armed"]
                or recovery is None or not recovery["source_matched"] or not recovery["receipt"]["success"]):
            raise ValueError(f"Active placement or BASE passage still unproven: {row['condition_id']}")
        origin = Path(physical_proof["source_evidence"])
        if not physical_proof["physical_protocol_verified"] or hashfile(origin) != physical_proof["evidence_sha256"]:
            raise ValueError(f"Physical evidence changed: {row['id']}")
        gate[row["id"]] = (row, physical_proof["initial_state"], proof, recovery, origin)
    if len(gate) != 16:
        raise ValueError("The entire pre-allocated placement stage must pass its own gate")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    directory = args.output.parent / "placement-evidence"
    directory.mkdir(exist_ok=True)
    entries = {}
    for row_id, (row, initial, active, recovery, origin) in gate.items():
        proof = directory / (row_id.replace("/", "-") + ".json")
        proof.write_text(json.dumps(dict(row=row_id, official_physical=json.loads(origin.read_text()),
                                       intervention_check=active, recovery=recovery), indent=2) + "\n")
        item = {"initial_state": initial, "evidence": str(proof.relative_to(args.output.parent)),
                "evidence_sha256": hashfile(proof)}
        if row["arm"] == "placement_only":
            item["active_candidate_arm"] = "placement_only"
        entries[row_id] = item
    args.output.write_text(json.dumps(dict(plan_sha256=hashfile(args.schedule),
                                          manifest_sha256=schedule["task_manifest_sha256"],
                                          rows=entries), indent=2) + "\n")


if __name__ == "__main__":
    main()
