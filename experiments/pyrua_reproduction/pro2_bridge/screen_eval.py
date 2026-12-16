"""Score the expanded ABC screen against the original 132 and fresh spot checks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .improvement_eval import accepted_usage, read_ledgers, summarize


def case_breakdown(comparisons):
    cases = defaultdict(list)
    for pair in comparisons:
        cases[pair["case"]].append(pair)
    return {
        case: dict(pairs=len(rows),
                   frozen_successes=sum(row["frozen_success"] for row in rows),
                   candidate_successes=sum(row["candidate_success"] for row in rows),
                   rescued=sum(not row["frozen_success"] and row["candidate_success"] for row in rows),
                   regressed=sum(row["frozen_success"] and not row["candidate_success"] for row in rows))
        for case, rows in cases.items()
    }


def evaluate(plan_path, ledger_path):
    plan = json.loads(plan_path.read_text())
    entries = read_ledgers(plan_path, [ledger_path]) if ledger_path.exists() else {}
    allocated = {row["id"]: row for row in plan["runs"]}
    if not entries.keys() <= allocated.keys():
        raise ValueError("Unallocated screen episode")
    scores = {}
    for key, entry in entries.items():
        score = accepted_usage(Path(entry["out_dir"]), allocated[key])
        if (score["initial"], score["episode_id"], score["success"], score["steps"], score["requests"]) != (
                entry["initial_state"], entry["receipt"]["episode_id"], entry["success"],
                entry["steps"], entry["calls"]):
            raise ValueError(f"Raw execution and ledger disagree on {key}")
        scores[key] = score

    comparisons = {}
    history_scores = {}
    history_rows = []
    for row in plan["runs"]:
        if row["arm"] != "combined":
            continue
        condition = row["condition_id"]
        original = plan["historical_references"][condition]
        frozen_key = f"{condition}/frozen"
        baseline_row = dict(row, id=frozen_key, arm="frozen")
        historic = accepted_usage(Path(original["folder"]), baseline_row)
        if (historic["initial"], historic["episode_id"]) != (original["initial_state"], original["episode_id"]):
            raise ValueError(f"Historical reference changed for {condition}")
        history_rows.extend((baseline_row, row))
        history_scores[frozen_key] = historic
        if row["id"] in scores:
            history_scores[row["id"]] = scores[row["id"]]
        if frozen_key in scores:
            contemporary = scores[frozen_key]
            if contemporary["initial"] != historic["initial"] or contemporary["episode_id"] == historic["episode_id"]:
                raise ValueError(f"Invalid new frozen control for {condition}")
            comparisons[condition] = dict(
                original_success=historic["success"], fresh_frozen_success=contemporary["success"],
                candidate_success=scores.get(row["id"], {}).get("success"),
                original_requests=historic["requests"], fresh_frozen_requests=contemporary["requests"],
                original_cost=historic["estimated_paper_usd"],
                fresh_frozen_cost=contemporary["estimated_paper_usd"],
            )

    historical = summarize(history_rows, history_scores)
    checked = summarize(
        history_rows,
        history_scores | {key: scores[key] for key in scores if key.endswith("/frozen")},
    )
    complete = len(scores) == len(allocated)
    passed = None
    if complete:
        cases = historical["comparisons"]
        rescued_tasks = {(p["suite"], p["task"]) for p in cases
                         if not p["frozen_success"] and p["candidate_success"]}
        base_losses = sum(p["case"] == "BASE" and p["frozen_success"] and not p["candidate_success"]
                          for p in cases)
        totals = historical["paired_totals"]
        old_cost, new_cost = (totals[arm]["estimated_paper_usd_per_success"]
                              for arm in ("frozen", "combined"))
        passed = dict(
            net_success_gain_at_least_two=historical["false_to_true"] - historical["true_to_false"] >= 2,
            gains_span_at_least_two_tasks=len(rescued_tasks) >= 2,
            no_original_base_success_lost=base_losses == 0,
            cost_per_success_does_not_increase=(new_cost is not None and old_cost is not None
                                                and new_cost <= old_cost),
            gains_still_positive_using_fresh_controls=checked["false_to_true"] > checked["true_to_false"],
        )
    return dict(planned=len(allocated), registered=len(scores), complete=complete,
                historical_pairs={k: v for k, v in historical.items()
                                  if k not in {"planned", "registered", "pending"}},
                historical_pairs_by_case=case_breakdown(historical["comparisons"]),
                historical_pairs_with_fresh_checks_substituted={k: v for k, v in checked.items()
                                                               if k not in {"planned", "registered", "pending"}},
                fresh_frozen_checks=comparisons, screen_checks=passed,
                favorable_screen=all(passed.values()) if passed is not None else None,
                registered_results=scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("ledger", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    score = evaluate(args.plan, args.ledger)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(score, ensure_ascii=False, indent=2) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
