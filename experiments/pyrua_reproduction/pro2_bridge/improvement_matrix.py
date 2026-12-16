"""Freeze the first two candidate comparison schedules without launching them."""

import argparse
import json
from pathlib import Path
import random


def schedule(rows, *, candidate, expected, random_seed):
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise ValueError(f"Unexpected condition list for {candidate}")
    groups = {}
    for row in rows:
        idx = (row["suite"], row["base_task_id"], row["seed"], row["init_state_id"])
        groups.setdefault(idx, []).append(row)
    rng = random.Random(random_seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    runs = []
    for key in keys:
        block = []
        for row in sorted(groups[key], key=lambda item: item["case_id"]):
            for arm in ("frozen", candidate):
                block.append({**row, "condition_id": row["id"],
                              "id": f'{row["id"]}/{arm}', "arm": arm,
                              "model_request_limit": 40, "prefix_steps": 0})
        if len(block) != 4 or {r["case_id"] for r in block} & {"BASE"} != {"BASE"}:
            raise ValueError(f"Incomplete task-and-seed block: {key}")
        rng.shuffle(block)
        runs.extend(block)
    return [{**r, "order": index} for index, r in enumerate(runs, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    grasp = json.loads((args.reports / "heldout24-no-model/24条无模型清单.json").read_text())
    place = json.loads((args.reports / "phase3-recovery/正式12清单.json").read_text())
    if grasp["task_manifest_sha256"] != place["task_manifest_sha256"]:
        raise ValueError("Candidate stages use different official manifests")
    result = {
        "task_manifest_sha256": grasp["task_manifest_sha256"],
        "stage_status": "schedule_only_waiting_for_offline_candidate_acceptance",
        "random_seeds": {"grasp": 20261214, "placement": 20261215},
        "grasp": schedule([row for row in grasp["runs"]
                           if row["suite"] == "libero_spatial" and row["base_task_id"] == 8
                           and row["case_id"] in {"BASE", "D01"}],
                          candidate="grasp_only", expected=4, random_seed=20261214),
        "placement": schedule([row for row in place["runs"]
                               if row["case_id"] in {"BASE", "D02"}],
                              candidate="placement_only", expected=8, random_seed=20261215),
    }
    result["runs"] = [{**row, "stage": stage_id}
                      for stage_id, stage in enumerate(("grasp", "placement"))
                      for row in result[stage]]
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
