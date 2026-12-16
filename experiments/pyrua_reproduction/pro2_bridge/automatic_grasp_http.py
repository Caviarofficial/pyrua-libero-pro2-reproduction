"""No-model automatic grasp phase coverage against official fixed-action fixtures."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .automatic_grasp import AutomaticGrasp
from .dynamic_1024 import AuditedRemote
from .visual_archive import VisualArchive


def scenario(root, task, seed, variant, mode, segment, output, archive_root=None):
    fixture = root / f"t{task}-s{seed}-D18"
    fixed = json.loads((fixture / "fixed-actions.json").read_text())
    cap = max(int(x.stem.rsplit("-", 1)[1]) for x in fixture.glob("D18-*.npz"))
    remote = AuditedRemote(os.environ["PYRUA_PRO2_URL"])
    events = []

    def record(event):
        events.append(event)
        print(json.dumps(dict(task=task, seed=seed, variant=variant, mode=mode, **event)),
              file=output, flush=True)

    observer = AutomaticGrasp(segment, record)
    archive = None
    if archive_root is not None:
        archive = VisualArchive(archive_root / f"t{task}-s{seed}-{mode}")
    label = "cream_cheese_1" if task == 1 else "chocolate_pudding_1"
    official = []
    try:
        remote.reset(suite="libero_object", task_id=task, seed=seed, init_state_id=seed-142,
                     variant=variant, control_mode="relative", max_steps=280,
                     camera_width=1024, camera_height=1024)
        for index, action in enumerate(fixed[:cap], 1):
            if mode == "empty" and index > 25:
                # Keep lateral alignment away from the object before closing.
                action = [0., .65, 0., 0., 0., 0., -1.] if index <= 40 else action
            packet, _, done, truncated, _ = remote.step(np.asarray(action, dtype=np.float32))
            assert not done and not truncated
            if archive is not None and action[6] > 0:
                archive.save(packet, index, remote.reply.get("request_id"))
            phase = observer.update(packet, action, index)
            raw = remote.reply["sensor_audit"]["motion"]["objects"][label]
            official.append(dict(step=index, phase=phase, bilateral=raw["bilateral_gripper_contact"],
                                 z=raw["xyz"][2]))
        record(dict(event="coverage", session_id=remote.session_id, final_phase=observer.phase,
                    segment_calls=observer.segment_calls,
                    transition_steps={e["phase"]: e["step"] for e in events
                                      if e["event"] == "grasp_phase"},
                    official_contact_steps=[r["step"] for r in official if r["bilateral"]],
                    official_trigger=remote.reply["sensor_audit"]["trigger_step"]))
    finally:
        remote.close_transport()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sam", required=True)
    parser.add_argument("--task", type=int, choices=(1, 8))
    parser.add_argument("--seed", type=int, choices=(142, 143))
    parser.add_argument("--archive-root", type=Path)
    args = parser.parse_args()
    if args.archive_root:
        args.archive_root.mkdir(exist_ok=False)
    sam = Sam3Client(HttpRpcClient(args.sam), timeout_s=90)
    with args.output.open("x") as stream:
        for task, seed, variant, mode in [
            (1, 142, "BASE", "normal"), (1, 142, "D18", "drop"), (1, 142, "BASE", "empty"),
            (1, 143, "BASE", "normal"), (1, 143, "D18", "drop"),
            (8, 142, "BASE", "normal"), (8, 142, "D18", "drop"),
            (8, 143, "BASE", "normal"), (8, 143, "D18", "drop"),
        ]:
            if (args.task is None or args.task == task) and (args.seed is None or args.seed == seed):
                scenario(args.fixture_root, task, seed, variant, mode, sam.segment, stream,
                         args.archive_root)


if __name__ == "__main__":
    main()
