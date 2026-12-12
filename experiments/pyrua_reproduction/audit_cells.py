"""Locate cell boundaries using conserved simulator-frame counts and real feedback."""
import argparse
import json
from pathlib import Path
from read_cell_inputs import cell_inputs


def audit_episode(directory):
    result = json.loads((directory / "result.json").read_text())
    ledger = [json.loads(line) for line in (directory / "calls.jsonl").read_text().splitlines()]
    turns = json.loads((directory / "tool_turns.json").read_text())
    events = [json.loads(line) for line in (directory / "codex_events.jsonl").read_text().splitlines()]
    returned = []
    for event in events:
        item = event.get("item", {})
        if event.get("type") == "item.completed" and item.get("type") == "mcp_tool_call" and item.get("tool") == "python":
            content = item.get("result", {}).get("content", [])
            texts = [block["text"] for block in content if block.get("type") == "text"]
            feedback = json.loads(texts[0]) if texts else {}
            # Codex may serialize an MCP content envelope inside an outer text block.
            if isinstance(feedback, dict) and isinstance(feedback.get("content"), list):
                content = feedback["content"]
                texts = [block["text"] for block in content if block.get("type") == "text"]
                feedback = json.loads(texts[0]) if texts else {}
            returned.append({"feedback": feedback,
                             "image_blocks": sum(block.get("type") == "image" for block in content)})
    cells = [turn for turn in turns if turn["tool"] == "python"]
    if len(cells) != len(returned):
        raise ValueError(f"Cell/feedback count differs: {directory}")
    actual = cell_inputs(directory)
    if len(actual) != len(cells):
        raise ValueError('Actual rollout input count differs from cell ledger')
    for preview, receipt in zip(returned, actual):
        preview['event_preview_image_blocks'] = preview['image_blocks']
        preview['feedback'] = receipt['feedback']
        preview['image_blocks'] = len(receipt['images'])
        preview['actual_image_receipts'] = receipt['images']
    moving = [record for record in ledger if record.get("stateful") and (record.get("env_steps") or 0) > 0]
    ambiguous_zero = [record["index"] for record in ledger if record.get("stateful") and not record.get("env_steps")]
    cursor = 0
    rows = []
    pick_events = []
    for index, (turn, response) in enumerate(zip(cells, returned), start=1):
        expected = turn.get("env_steps")
        if expected is None:
            raise ValueError("Missing frame count")
        consumed = 0
        calls = []
        while consumed < expected and cursor < len(moving):
            call = moving[cursor]
            calls.append(call)
            consumed += call["env_steps"]
            cursor += 1
        if consumed != expected:
            raise ValueError(f"Frame conservation failed in cell {index}")
        feedback = response["feedback"]
        images = feedback.get("images", [])
        last_motion = calls[-1]["tool"] if calls else None
        delivery_qualified = len(images) == response['image_blocks'] and all(
            image['verified_image_encoding'] for image in response['actual_image_receipts'])
        has_wrist = delivery_qualified and any("wrist" in name for name in images) and response["image_blocks"] > 0
        candidate = delivery_qualified and last_motion == "pi0_pick" and not turn["terminated"] and not has_wrist
        for position, call in enumerate(calls):
            if call['tool'] != 'pi0_pick':
                continue
            later = calls[position + 1:]
            if later:
                category = 'later_motion_in_same_cell'
            elif not delivery_qualified:
                category = 'manual_image_delivery_alignment'
            elif turn['terminated']:
                category = 'episode_ended_at_boundary'
            elif has_wrist:
                category = 'wrist_already_returned_at_boundary'
            else:
                category = 'missing_wrist_at_pick_boundary'
            pick_events.append({'call_index': call['index'], 'cell': index,
                                'pick_heuristic': call['summary'],
                                'later_motion_tools_in_same_cell': [c['tool'] for c in later],
                                'coverage_category': category,
                                'interpretation': 'Mechanical timing classification; not a physical grasp-success label'})
        rows.append({
            "cell": index, "code": str(directory / "workspace" / f"cell_{index:03d}.py"),
            "moving_call_indices": [call["index"] for call in calls],
            "last_positive_step_motion": last_motion,
            "pick_signals": [call["summary"] for call in calls if call["tool"] == "pi0_pick"],
            "returned_image_names": images, "returned_image_blocks": response["image_blocks"],
            "event_preview_image_blocks": response['event_preview_image_blocks'],
            "actual_image_receipts": response['actual_image_receipts'],
            "image_name_block_count_matches": len(images) == response['image_blocks'],
            "image_delivery_qualified": delivery_qualified,
            "returned_wrist_image": has_wrist,
            "candidate_missing_wrist_boundary": candidate,
            "manual_visual_readability": "pending" if candidate else "not_candidate",
            "mapping_caveat": "Zero-step stateful calls require manual alignment" if ambiguous_zero else None,
        })
    if cursor != len(moving):
        raise ValueError("Unassigned motion records")
    mapped = {event['call_index'] for event in pick_events}
    all_picks = [call for call in ledger if call['tool'] == 'pi0_pick']
    for call in all_picks:
        if call['index'] not in mapped:
            pick_events.append({'call_index': call['index'], 'cell': None,
                                'coverage_category': 'manual_zero_step_or_error_alignment',
                                'pick_heuristic': call['summary']})
    if len(pick_events) != len(all_picks):
        raise ValueError('Pick context audit omitted or duplicated a ledger call')
    return {"episode": str(directory), "official_success": result["environment_success"],
            "cell_count": len(rows), "motion_step_conservation": True,
            "zero_step_stateful_indices": ambiguous_zero, "cells": rows,
            "pick_events": pick_events,
            "image_artifact_reads": [
                {'call_index': call['index'], 'name': call.get('kwargs', {}).get('name'),
                 'ok': call['ok'], 'error': call.get('error')}
                for call in ledger if call['tool'] == 'artifact'
                and str(call.get('kwargs', {}).get('name', '')).lower().endswith('.png')],
            "image_read_scope": 'All PNG artifact reads, including direct policy reads and attachment reads; not a show-request-only denominator.'}


parser = argparse.ArgumentParser()
parser.add_argument("episode", type=Path, nargs="+")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
reports = [audit_episode(path) for path in args.episode]
args.out.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"episodes": len(reports),
                  "candidate_cells": sum(row["candidate_missing_wrist_boundary"]
                                         for report in reports for row in report["cells"])}))
