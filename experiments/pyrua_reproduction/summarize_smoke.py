"""Build descriptive metrics for the qualified single smoke pair."""
import json
from pathlib import Path

root = Path("/media/caviar/CB11C1184414F5E2/agentic robot/pyrua-reproduction-20261211")
a = root / "smoke-A-t7-s2-attempt3-seeded"
b = root / "smoke-B-t7-s2-attempt2-seeded"
native = json.loads(next(a.glob("transcript*.json")).read_text())
code = json.loads((b / "result.json").read_text())
state = json.loads((a / "states.json").read_text())
events = [json.loads(line) for line in Path(native["stats"]["raw_stream_path"]).read_text().splitlines()]
usage = [event["payload"]["token_usage"]["total"] for event in events
         if event.get("method") == "thread/tokenUsage/updated"]
request_updates = len({json.dumps(item, sort_keys=True) for item in usage})
import cv2
video = cv2.VideoCapture(str(a / "episode.mp4"))
a_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
video.release()
result = {
    "scope": "one preselected task and one seed; descriptive smoke only",
    "initial_cameras": json.loads((root / "smoke-seeded-initial-comparison.json").read_text()),
    "requested_model": "gpt-6-astra", "backend_identity": "unverified",
    "A": {"official_success": state["steps"][-1]["terminated"],
          "interface_calls": native["stats"]["tool_calls"],
          "agent_messages": native["stats"]["turns_used"],
          "distinct_token_usage_updates": request_updates,
          "input_tokens": native["stats"]["total_input_tokens"],
          "cached_input_tokens": native["stats"]["total_cached_input_tokens"],
          "output_tokens": native["stats"]["total_output_tokens"],
          "recorded_simulator_frames": a_frames,
          "episode_elapsed_s": native["elapsed_s"]},
    "B": {"official_success": code["environment_success"],
          "interface_calls": code["generation"]["tool_calls"],
          "input_tokens": code["generation"]["input_tokens"],
          "cached_input_tokens": code["generation"]["cached_input_tokens"],
          "output_tokens": code["generation"]["output_tokens"],
          "recorded_simulator_frames": code["env_steps_total"],
          "episode_elapsed_s": code["total_wall_s"]},
    "limitations": [
        "40 native agent-message turns and 40 code cells have different semantics.",
        "Usage-update count is an observable telemetry measure, not an audited wire-request counter.",
        "CPU SAM3 and current Codex stack differ from paper setup.",
        "Native memory-related prompt is retained; each arm receives the same static guides.",
        "No measured monetary bill; tokens include cached tokens.",
    ],
}
(root / "smoke-paired-summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
