"""Official Spatial 8 scripted closing and lifting with candidate shadow checks."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .automatic_grasp import AutomaticGrasp
from .dynamic_1024 import AuditedRemote


def run(seed, case, segment, out):
    remote = AuditedRemote(os.environ["PYRUA_PRO2_URL"])
    events = []
    observations = []

    def record(row):
        events.append(row)
        print(json.dumps({"seed": seed, "case": case, **row}), file=out, flush=True)

    observer = AutomaticGrasp(segment, record)
    target_name = "akita_black_bowl_1"
    try:
        packet, _ = remote.reset(suite="libero_spatial", task_id=8, seed=seed,
                                 init_state_id=seed-142, variant=case, control_mode="relative",
                                 camera_width=1024, camera_height=1024, max_steps=220)
        # Oracle data controls only this scripted fixture. observe() below
        # receives only the same policy-visible packet as the normal runtime.
        start = np.array(remote.reply["sensor_audit"]["motion"]["objects"][target_name]["xyz"])
        fixed_xy = start[:2] + [.034, 0.]
        def send(action):
            nonlocal packet
            packet, _, done, truncated, _ = remote.step(np.array(action, dtype=np.float32))
            if done or truncated:
                raise RuntimeError("Fixture unexpectedly ended before completing the lift")
            step = remote.next_step_index
            observer.update(packet, action, step)
            audit = remote.reply["sensor_audit"]["motion"]
            observations.append(dict(step=step, contacts=[name for name, entity in audit["objects"].items()
                if entity["bilateral_gripper_contact"]], z=audit["objects"][target_name]["xyz"][2]))

        def move(xyz, grip, budget):
            for _ in range(budget):
                error = np.asarray(xyz) - packet["robot0_eef_pos"]
                if np.linalg.norm(error) <= .005:
                    break
                send(np.r_[np.clip(error / .038, -.75, .75), [0., 0., 0., grip]])

        move([*fixed_xy, start[2]+.160], -1., 65)
        move([*fixed_xy, start[2]+.032], -1., 52)
        for _ in range(28):
            send([0., 0., 0., 0., 0., 0., 1.])
        move([*fixed_xy, start[2]+.150], 1., 48)
        stable = [b["step"] for a,b,c in zip(observations, observations[1:], observations[2:])
                  if all(target_name in x["contacts"] and x["z"] >= start[2]+.02 for x in (a,b,c))]
        other = sorted({name for item in observations for name in item["contacts"] if name != target_name})
        record(dict(event="fixture_result", session=remote.session_id, steps=remote.next_step_index,
                    trigger=remote.reply["sensor_audit"]["trigger_step"], target_stable=stable,
                    other_contact_objects=other, final_phase=observer.phase,
                    grasp_segments=observer.segment_calls))
    finally:
        remote.close_transport()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--sam", required=True)
    p.add_argument("--one-seed", type=int, choices=(142,143))
    a = p.parse_args()
    sam = Sam3Client(HttpRpcClient(a.sam), timeout_s=180)
    with a.output.open("x") as stream:
        for seed in (142, 143):
            if a.one_seed not in (None, seed):
                continue
            for case in ("BASE", "D01", "D14", "S11"):
                run(seed, case, sam.segment, stream)


if __name__ == "__main__":
    main()
