"""Check the comparison schedule against the prior physical qualifications."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(rows, phases, catalog_sha):
    verified = []
    for row in rows:
        stage = row["stage"]
        plan_path, gate_path = phases[stage]
        source = json.loads(plan_path.read_text())
        gate = json.loads(gate_path.read_text())
        if gate["manifest_sha256"] != catalog_sha or gate["plan_sha256"] != digest(plan_path):
            raise ValueError(f"Prior evidence is not tied to this official plan: {gate_path}")
        original, = (x for x in source["runs"] if x["id"] == row["condition_id"])
        proof = gate["rows"][row["condition_id"]]
        artifact = gate_path.parent / proof["evidence"]
        if digest(artifact) != proof["evidence_sha256"]:
            raise ValueError(f"Prior physical evidence has changed: {artifact}")
        fields = ("suite", "base_task_id", "case_id", "bddl_sha256", "max_steps",
                  "seed", "init_state_id", "action_schema_version", "observation_schema_version")
        if any(row[field] != original[field] for field in fields):
            raise ValueError(f"Paired condition has drifted: {row['id']}")
        verified.append({"id": row["id"], "physical_protocol_verified": True,
                         "active_candidate_validation": "pending",
                         "seed": row["seed"], "initial_state": proof["initial_state"],
                         "source_evidence": str(artifact), "evidence_sha256": proof["evidence_sha256"]})
    return verified


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("schedule", type=Path)
    p.add_argument("--grasp", type=Path, nargs=2, required=True, metavar=("PLAN", "GATE"))
    p.add_argument("--placement", type=Path, nargs=2, required=True, metavar=("PLAN", "GATE"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    schedule = json.loads(args.schedule.read_text())
    rows = verify(schedule["runs"], (args.grasp, args.placement), schedule["task_manifest_sha256"])
    args.out.write_text(json.dumps({"schedule_sha256": digest(args.schedule),
                                    "rows_checked": len(rows), "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
