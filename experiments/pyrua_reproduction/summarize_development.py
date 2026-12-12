"""Summarize retained attempts without interpreting running or missing rows as failures."""
import csv
import collections
import json
import os
from pathlib import Path

root = Path(os.environ["PYRUA_STUDY_ROOT"])
allocation = json.loads((Path(__file__).parent / "allocation.json").read_text())
summary = []
for index, row in enumerate(row for row in allocation["rows"] if row["split"] == "development"):
    name = f'{index:02d}-{row["arm"]}-{row["suite"]}-t{row["task"]}-s{row["seed"]}'
    directory = root / "development" / name
    attempt = root / "development" / (name + ".attempt.json")
    record = {**row, "index": index, "episode": str(directory),
              "status": "not_started", "official_success": None,
              "input_tokens": None, "cached_input_tokens": None, "output_tokens": None,
              "planner_wall_s": None, "startup_s": None}
    if not attempt.exists():
        summary.append(record)
        continue
    metadata = json.loads(attempt.read_text())
    record["status"] = "running" if metadata["returncode"] is None else "finished"
    record["returncode"] = metadata["returncode"]
    if metadata["returncode"] not in (None, 0):
        record["status"] = "technical_error"
        if metadata.get("reviewed_completion") == "completed_with_recovered_transport_error":
            record["status"] = "finished"
            record["completion_warning"] = metadata["reviewed_completion"]
    if row["arm"] == "B" and (directory / "result.json").exists():
        result = json.loads((directory / "result.json").read_text())
        usage = result.get("generation", {})
        record.update(official_success=result["environment_success"],
                      outcome=result["status"], elapsed_s=result.get("total_wall_s"),
                      planner_wall_s=result.get("policy_wall_s"), startup_s=result.get("startup_s"),
                      input_tokens=usage.get("input_tokens"),
                      cached_input_tokens=usage.get("cached_input_tokens"),
                      output_tokens=usage.get("output_tokens"))
    if row["arm"] == "A":
        transcripts = list(directory.glob("transcript*.json"))
        if transcripts:
            result = json.loads(transcripts[0].read_text())
            usage = result.get("stats", {})
            states = json.loads((directory / "states.json").read_text())["steps"]
            record.update(official_success=bool(states[-1]["terminated"]),
                          outcome=(result.get("finish") or {}).get("status"),
                          elapsed_s=result.get("elapsed_s"),
                          planner_wall_s=usage.get("elapsed_s"),
                          input_tokens=usage.get("total_input_tokens"),
                          cached_input_tokens=usage.get("total_cached_input_tokens"),
                          output_tokens=usage.get("total_output_tokens"))
    state_path = directory / 'states.json'
    if record['status'] == 'finished' and state_path.exists():
        saved = json.loads(state_path.read_text())['steps']
        actions = [state for state in saved if state.get('command')]
        picks = [state for state in actions if state['command'].get('action') == 'pi0_pick']
        vla = [state for state in actions if isinstance(state.get('result', {}).get('chunks_used'), int)]
        record['saved_action_count'] = len(actions)
        record['saved_primitive_counts'] = dict(collections.Counter(state['command']['action'] for state in actions))
        record['reported_vla_chunks'] = sum(state['result']['chunks_used'] for state in vla)
        record['pick_calls_in_saved_states'] = len(picks)
        record['pick_heuristic_false_count'] = sum(state.get('result', {}).get('success') is False for state in picks)
        record['pick_sampling'] = [{'state_index': state['step_idx'],
                                   'requested_max_chunks': state['command'].get('max_chunks', state.get('result', {}).get('max_chunks')),
                                   'reported_chunks_used': state.get('result', {}).get('chunks_used'),
                                   'pick_heuristic_success': state.get('result', {}).get('success'),
                                   'environment_terminated': state.get('terminated')}
                                  for state in picks]
    summary.append(record)
output = root / "development-summary.json"
output.write_text(json.dumps(summary, indent=2) + "\n")
fields = list(dict.fromkeys(key for row in summary for key in row))
with (root / "development-summary.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary)
print(json.dumps({"planned": len(summary),
                  "finished": sum(row["status"] == "finished" for row in summary),
                  "completed_with_transport_warning": sum(bool(row.get("completion_warning")) for row in summary),
                  "technical_errors": sum(row["status"] == "technical_error" for row in summary),
                  "running": sum(row["status"] == "running" for row in summary)}))
