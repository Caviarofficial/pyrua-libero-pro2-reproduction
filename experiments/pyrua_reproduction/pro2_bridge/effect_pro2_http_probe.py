"""No-model evidence probe using the same fixed trace for BASE and D10."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from libero_remote import RemoteLiberoEnv

from .acceptance import actions
from .effect_landmark_probe import LandmarkBinding
from .effect_pro2_rgbd import Pro2LandmarkAdapter
from .effect_shadow import attach_effect_shadow


def probe(url, condition):
    remote = RemoteLiberoEnv(url, timeout=120)
    messages = []
    handle = remote._transport._handle

    def logged(response):
        reply = handle(response)
        messages.append(reply.get("sensor_audit") or {})
        return reply

    remote._transport._handle = logged
    try:
        current, _ = remote.reset(suite="libero_spatial", task_id=0, variant=condition,
                                  seed=142, init_state_id=0, control_mode="relative",
                                  camera_height=1024, camera_width=1024, max_steps=64)
        binding = LandmarkBinding("red carton", "fixed stove", (136, 185), (113, 130), .015, .04, True)
        adapter = Pro2LandmarkAdapter(binding=binding, tool="observe_motion_result", camera="agentview",
                                     policy=True, receipt_step=lambda: remote.next_step_index,
                                     seed_observation=current)
        records, sources = [], []

        def run(_, arguments):
            nonlocal current
            current, _, terminated, truncated, _ = remote.step(arguments["actions"])
            return SimpleNamespace(result={"terminated": terminated, "truncated": truncated})

        toolkit = SimpleNamespace(execute_tool=run)
        attach_effect_shadow(toolkit, prepare=lambda n, a: adapter.prepare(n, a, current),
                             observe=lambda q: adapter.observe(q, current),
                             step=lambda: remote.next_step_index, record=records.append)
        for action in actions(64):
            reply = toolkit.execute_tool("observe_motion_result", {"actions": action}).result
            packet = adapter.packet(current)
            sources.append({"step": remote.next_step_index, "is_current": packet is not None,
                            "source": packet["source_step"] if packet is not None else None})
            if reply["terminated"] or reply["truncated"]:
                break
        terminal = remote.result()
        return {"condition": condition, "seed": 142, "scope": "fixed open-gripper diagnostic",
                "carton_reference_status": records, "source_checks": sources,
                "official_event_audit": next((m.get("events", []) for m in reversed(messages) if m), []),
                "official_terminal": {"steps": terminal["step_count"], "success": terminal["success"]}}
    finally:
        remote.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [probe(args.url, condition) for condition in ("BASE", "D10")]
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
