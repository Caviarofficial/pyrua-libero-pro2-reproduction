"""Run the automatic placement shadow path through the real tool and action entry."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from pyrualean.arms import ArmToolkit
from rpent.memory import MemoryManager
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .candidate_monitor import CandidateMonitor, PlacementIntervention
from .client import LiberoEnv
from .dynamic_1024 import AuditedRemote
from .host import build_robot


def run(root, segment, output, variant, temp, active=False):
    task_tag, seed_tag, _ = root.name.split("-")
    task, seed = int(task_tag[1:]), int(seed_tag[1:])
    actions = json.loads((root / "fixed-actions.json").read_text())
    cap = int(sorted(root.glob(f"{variant}-*.npz"))[1].stem.rsplit("-", 1)[-1])
    remote = AuditedRemote(os.environ["PYRUA_PRO2_URL"])
    events = []

    def record(row):
        events.append(row)
        print(json.dumps({"task": task, "seed": seed, "variant": variant, **row}), file=output, flush=True)

    monitor = PlacementIntervention(segment, record) if active else CandidateMonitor(
        segment, record, "placement_shadow")
    env = LiberoEnv(remote, native_policy_inputs=True, candidate_monitor=monitor,
                    suite="libero_object", task_id=task, seed=seed, init_state_id=seed - 142,
                    variant=variant, control_mode="relative",
                    camera_width=1024, camera_height=1024, max_steps=280)
    robot, toolkit = build_robot(env, temp / "artifacts",
        memory=MemoryManager(root=temp / "memory", memory_access="read_only"))
    try:
        for action in actions[:cap]:
            env.step(action)
        arm = ArmToolkit(robot, arm="cells", workspace=temp / "workspace", feedback="pure", images="none")
        monitor.primitive = "release"
        result = arm.execute_tool("python", {"code": "robo.release(max_steps=2)"})
        expected = cap if active and variant == "D02" else cap + 2
        # Truth and official triggering are read only after the prediction.
        record({"event": "active_gate_receipt" if active else "shadow_receipt",
                "session_id": remote.session_id, "step": remote.next_step_index,
                "official_trigger": remote.reply["sensor_audit"]["trigger_step"],
                "armed": any(e["event"] == "placement_shadow_armed" for e in events),
                "grasp_segment_calls": monitor.grasp.segment_calls, "expected_step": expected,
                "passed": remote.next_step_index == expected,
                "tool_error": getattr(result, "result", {}).get("exception")})
    finally:
        try:
            toolkit.close()
        finally:
            env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sam", required=True)
    p.add_argument("--active", action="store_true")
    p.add_argument("--all-blocks", action="store_true")
    args = p.parse_args()
    sam = Sam3Client(HttpRpcClient(args.sam), timeout_s=90)
    with args.output.open("x") as stream, TemporaryDirectory(prefix="pro2-auto-shadow-") as temp:
        blocks = sorted(args.fixture.glob("*-D02")) if args.all_blocks else [args.fixture]
        for block in blocks:
            for case in ("BASE", "D02"):
                run(block, sam.segment, stream, case, Path(temp) / block.name / case, args.active)


if __name__ == "__main__":
    main()
