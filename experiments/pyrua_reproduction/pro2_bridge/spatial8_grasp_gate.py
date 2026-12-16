"""Spatial 8 grasp qualification with frozen low-level policy and no planner."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from pyrualean.hosts.common import RpentBackend
from pyrualean.libero import LiberoRobot
from pyrualean._backend import ToolError

from .action_barrier import CandidateActionBlocked
from .model_play import boot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v2"))
from runtime import start_services, terminate


PREPOSES = {
    142: ((-.1101, .1465, 1.1544), (-.0116, .3064, 1.1304)),
    143: ((-.1037, .1685, 1.1375), (-.0047, .3320, 1.1004)),
}


def run(out, seed, variant, endpoints):
    os.environ.update(PYRUA_PRO2_VARIANT=variant, PYRUA_PRO2_INIT_STATE_ID=str(seed - 142),
                      PYRUA_PRO2_MAX_STEPS="220", PYRUA_PRO2_CANDIDATE_ARM="grasp_only")
    directory = out / f"{seed}-{variant}"
    directory.mkdir()
    toolkit, _ = boot(SimpleNamespace(suite="libero_spatial", task=8, seed=seed), directory,
                      vla_endpoint=endpoints["vla"], sam3_endpoint=endpoints["sam3"])
    env = toolkit.primitives.env
    robot = LiberoRobot(RpentBackend(toolkit))
    summary = {}
    try:
        first, second = PREPOSES[seed]
        robot.move_to(list(first), gripper=-1, max_steps=25)
        robot.move_to(list(second), gripper=-1, max_steps=25)
        start = env.remote.next_step_index
        try:
            result = robot.pi0_pick("pick up the black bowl next to the plate", max_chunks=12,
                                    gripper_open_thresh=0, gripper_closed_thresh=.06,
                                    descent_thresh=.10, lift_thresh=.05)
            summary["original_or_accepted_success"] = result.success
        except ToolError as exc:
            summary["tool_error"] = str(exc)
        end = env.remote.next_step_index
        if env.candidate_monitor.block_transport and not (env.terminated or env.truncated):
            try:
                env.step([0, 0, .1, 0, 0, 0, 1])
            except CandidateActionBlocked:
                summary["transport_blocked_before_submit"] = env.remote.next_step_index == end
            else:
                raise RuntimeError("Rejected grasp allowed a subsequent carrying action")
        events = [json.loads(x) for x in (directory / "pro2-events.jsonl").read_text().splitlines()]
        samples = [x for x in events if x["event"] == "observation"]
        terminal = samples[-1]["audit"].get("trigger_step")
        target_at_start = samples[0]["audit"]["motion"]["objects"]["akita_black_bowl_1"]["xyz"][2]
        objects = [(x["step"], x["audit"]["motion"]["objects"]) for x in samples if x["step"] >= start]
        holding_target = []
        other_held = set()
        for step, items in objects:
            target = items["akita_black_bowl_1"]
            if target["bilateral_gripper_contact"] and target["xyz"][2] >= target_at_start + .02:
                holding_target.append(step)
            other_held.update(k for k, v in items.items() if k != "akita_black_bowl_1"
                              and v["bilateral_gripper_contact"])
        phases = [x for x in events if x["event"] == "grasp_phase"]
        summary.update(seed=seed, variant=variant, start=start, end=end,
                       trigger_step=terminal, target_lift_steps=holding_target,
                       other_bilateral_objects=sorted(other_held), phases=phases,
                       endpoint_rejections=[x for x in events
                                            if x["event"] == "candidate_grasp_endpoint_rejected"],
                       actions_withheld=[x for x in events if x["event"]=="candidate_withheld_action"],
                       model_requests=0)
        (directory / "gate-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        toolkit.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--only-seed", type=int, choices=(142, 143))
    a = p.parse_args()
    a.output.mkdir()
    services, endpoints = start_services(a.output, os.environ.copy())
    try:
        rows = []
        for seed in (142, 143):
            if a.only_seed not in (None, seed):
                continue
            for variant in ("BASE", "D01", "D14", "S11"):
                rows.append(run(a.output, seed, variant, endpoints))
        (a.output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    finally:
        for service in reversed(services):
            terminate(service)


if __name__ == "__main__":
    main()
