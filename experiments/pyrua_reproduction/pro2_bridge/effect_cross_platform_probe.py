"""Replay public proprioceptive endpoints from archived RoboCasa execution."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .effect_receipt import RelativeSample
from .effect_shadow import RelativeEffectRequest, attach_effect_shadow


def replay(path):
    before, after = json.loads(path.read_text())["steps"]
    receipt = after["result"]
    recorded = []
    current = before

    def observe(_):
        return RelativeSample("mobile_base", "world", "archive_state_index", current["step_idx"],
                              tuple(current["state"]["robot0_base_pos"]), 0.)

    # This probe checks measured displacement only. It makes no assumption
    # about which destination the skill ought to reach.
    def prepare(_, __):
        return RelativeEffectRequest(observe(None), minimum_m=.05, expected_change=True)

    def execute(_, __):
        nonlocal current
        current = after
        return SimpleNamespace(result=receipt)

    toolkit = SimpleNamespace(execute_tool=execute)
    attach_effect_shadow(toolkit, prepare=prepare, observe=observe,
                         step=lambda: current["step_idx"], record=recorded.append)
    command = after["command"]
    returned = toolkit.execute_tool(command["action"], command)
    if returned.result is not receipt or len(recorded) != 1:
        raise RuntimeError("Probe changed the recorded tool receipt")
    return {"source": str(path), "base_motion_only": recorded[0],
            "requested_prompt": command.get("prompt"),
            "executed_prompt": receipt.get("effective_prompt"),
            "predicate_evaluation": {"tool_status": receipt.get("status"),
                                     "official_success": after["extras"]["success"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps([replay(path) for path in args.archives], ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
