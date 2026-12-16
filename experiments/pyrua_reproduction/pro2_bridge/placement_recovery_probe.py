"""Exercise an RGB-D placement update through the official Pro2.0 HTTP entry."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyrualean.arms import ArmToolkit
from rpent.memory import MemoryManager
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .action_barrier import ActionBarrier, GoalCheck
from .candidate_monitor import CandidateMonitor, PlacementIntervention
from .client import LiberoEnv
from .container_geometry import (
    horizontal_rim_from_pixels, infer_rectangular_opening, mask_cloud, move_opening,
    register_basket_xy_yaw,
)
from .dynamic_1024 import AuditedRemote
from .host import build_robot
from .placement_observer import PlacementTarget
from scipy.spatial.transform import Rotation
from .placement_tracking import BasketReferenceVerifier, estimate_basket
from .sensor import camera_frame


def footprint(packet, segment):
    rgb, _, _ = camera_frame(packet, "agentview", policy=True)
    # This development fixture supplies a point picked on the visible blue box.
    result = segment(rgb, point=[106, 178], min_score=.2)
    if not result.found:
        raise ValueError("The held-box point did not produce a mask")
    cloud = mask_cloud(packet, "agentview", result.mask, policy=True)
    eef = packet["robot0_eef_pos"]
    relative = cloud - eef
    relative = relative[np.linalg.norm(relative, axis=1) < .075]
    if len(relative) < 15:
        raise ValueError("Not enough reconstructed held-box points near the gripper")
    return footprint_bounds(relative)


def footprint_bounds(relative):
    lo, hi = np.quantile(relative, [.05, .95], axis=0)
    if np.any(hi[:2] - lo[:2] < .008) or np.any(hi[:2] - lo[:2] > .085):
        raise ValueError("Estimated box width is unresolved or grazes the wrist")
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]), lo[2]


def rim_from_liner(packet, segment):
    rgb, _, _ = camera_frame(packet, "agentview", policy=True)
    mask = segment(rgb, text_prompt="white cloth inside basket", min_score=.2)
    geometry = infer_rectangular_opening(packet, mask.mask) if mask.found else None
    if geometry is None:
        raise ValueError("Automatic liner observation did not resolve four rim edges")
    return np.array(geometry["contour"]), geometry["height"]


def run(fixture, segment, artifact_dir, record, mode, automatic=False, active_policy=False,
        *, retain_opening_evidence=False):
    path = json.loads((fixture / "fixed-actions.json").read_text())
    variant = "BASE" if mode == "base" else "D02"
    task_field, seed_field, _ = fixture.name.split("-")
    task, seed = int(task_field[1:]), int(seed_field[1:])
    if not automatic and (task, seed) != (1, 142):
        raise ValueError("The manually annotated fixture only covers Object 1 / 142")
    captures = sorted(fixture.glob(f"{variant}-*.npz"))[:2]
    before_step, after_step = [int(p.stem.rsplit("-", 1)[-1]) for p in captures]
    remote = AuditedRemote(os.environ["PYRUA_PRO2_URL"])
    verifier = None

    def verify(obs, revision, step):
        return verifier(obs, revision, step)

    barrier = ActionBarrier(verify, record)
    monitor = (PlacementIntervention(segment, record, retain_opening_evidence=retain_opening_evidence)
               if active_policy else
               CandidateMonitor(segment, record, "grasp_shadow") if automatic else None)
    env = LiberoEnv(remote, native_policy_inputs=True,
                    action_barrier=None if active_policy else barrier, candidate_monitor=monitor,
                    suite="libero_object", task_id=task, seed=seed, init_state_id=seed - 142,
                    variant=variant, control_mode="relative", camera_width=1024,
                    camera_height=1024, max_steps=280)
    robot, toolkit = build_robot(env, artifact_dir / "robot",
        memory=MemoryManager(root=artifact_dir / "memory", memory_access="read_only"))
    try:
        before = None
        for step, action in enumerate(path[:after_step], 1):
            env.step(action)
            if step == before_step:
                before = env.observation
        assert before is not None and remote.next_step_index == after_step
        if automatic:
            if monitor.grasp.phase != "held":
                raise ValueError("Cannot initiate placement without automatic held evidence")
            try:
                bounded_rim, rim_z = rim_from_liner(before, segment)
            except ValueError:
                if mode != "recover":
                    raise
                bounded_rim, rim_z = None, None
        else:
            bounded_rim, rim_z = horizontal_rim_from_pixels(before, "agentview",
                [(107, 188), (107, 221), (127, 233), (127, 187)], policy=True)
        anchor = estimate_basket(before, before_step, segment)
        moved = estimate_basket(env.observation, after_step, segment)
        assert anchor is not None and moved is not None
        arm = ArmToolkit(robot, arm="cells", workspace=artifact_dir / "workspace",
                         feedback="pure", images="none")

        def execute(source):
            receipt = arm.execute_tool("python", {"code": source})
            record({"event": "cell", "step": remote.next_step_index, "program": source,
                    "receipt": str(receipt)[:5000]})
            return receipt

        if mode == "recover":
            if not active_policy:
                verifier = BasketReferenceVerifier(anchor, segment, record)
                barrier.arm(1)
            assert "visible basket moved" in str(execute("robo.release(max_steps=2)"))
            assert remote.next_step_index == after_step
            transform = register_basket_xy_yaw(
                mask_cloud(before, "agentview", anchor.mask, policy=True),
                mask_cloud(env.observation, "agentview", moved.mask, policy=True),
                bounded_rim.mean(axis=0) if bounded_rim is not None else anchor.center_xy,
                np.subtract(moved.center_xy, anchor.center_xy))
            if transform is None or transform["overlap_residual_m"] > .022:
                raise ValueError(f"Could not verify the new basket pose: {transform}")
            if bounded_rim is None:
                opening, rim_z = rim_from_liner(env.observation, segment)
                record({"event": "recovered_opening_from_live_liner", "step": remote.next_step_index})
            else:
                opening = move_opening(bounded_rim, transform)
        else:
            opening = bounded_rim
            transform = None
        if automatic:
            if mode == "recover":
                confirm, _ = rim_from_liner(env.observation, segment)
                if np.linalg.norm(confirm.mean(axis=0) - opening.mean(axis=0)) > .03:
                    raise ValueError("Reprojected and freshly segmented rim centers disagree")
            quat = env.observation["robot0_eef_quat_xyzw"]
            held_surface = monitor.grasp.anchor.local @ Rotation.from_quat(quat).as_matrix().T
            offsets, low_z = footprint_bounds(held_surface)
        else:
            offsets, low_z = footprint(env.observation, segment)
        xyz = env.observation["robot0_eef_pos"]
        placement = PlacementTarget.from_geometry(opening, offsets, rim_z, low_z, xyz[2])
        quat_ref = env.observation["robot0_eef_quat_xyzw"]
        record({"event": "visual_placement_target", "mode": mode, "step": remote.next_step_index,
                "transform": transform, "opening_xy": opening.tolist(), "automatic_observations": automatic,
                "object_offsets_xy": offsets.tolist(), "target_xyz": placement.release_xyz})
        for target in placement.waypoints(xyz[:2]):
            execute(f"robo.move_to({list(target)!r}, gripper=1, "
                    "max_steps=48, tol=0.006, step_clip=0.015)")
        step = remote.next_step_index
        packet = env.observation
        _, _, meta = camera_frame(packet, "agentview", policy=True)
        if abs(np.dot(quat_ref, packet["robot0_eef_quat_xyzw"])) < math.cos(.15 / 2):
            raise ValueError("Held-object footprint no longer matches the release orientation")

        def aligned(observation, observation_step):
            _, _, camera = camera_frame(observation, "agentview", policy=True)
            return placement.check(observation["robot0_eef_pos"],
                geometry_step=meta["frame_step"], current_source_step=camera["frame_step"],
                max_source_age=20, uncertainty_m=.022, descent_tolerance_m=.011)

        verifier = BasketReferenceVerifier(moved, segment, record, footprint_check=aligned)
        evidence = verifier(packet, 2, step)
        record({"event": "release_qualification", "mode": mode, "step": step,
                "alignment": str(aligned(packet, step)), "verification": str(evidence)})
        qualified = (evidence.valid if active_policy else
                     barrier.replace_goal(evidence, step) if mode == "recover" else True)
        if qualified:
            execute("robo.release(max_steps=20)")
        final_observation_reply = remote.reply
        terminal = remote.result() if env.terminated or env.truncated else None
        info = final_observation_reply.get("sensor_audit", {})
        record({"event": "official_result", "mode": mode, "step": remote.next_step_index,
                "local_success": env.success, "server_receipt": terminal,
                "session_id": remote.session_id, "episode_id": remote.episode_id,
                "official_motion_for_audit": info.get("motion"),
                "official_goals_for_audit": final_observation_reply.get("goal_predicate_progress")})
        print(json.dumps({"success": env.success, "steps": remote.next_step_index,
                          "release_qualified": evidence.valid}))
    finally:
        try:
            toolkit.close()
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sam", required=True)
    parser.add_argument("--mode", choices=("recover", "base", "stale"), default="recover")
    parser.add_argument("--automatic-observations", action="store_true")
    parser.add_argument("--active-policy", action="store_true")
    parser.add_argument("--retain-opening-evidence", action="store_true")
    args = parser.parse_args()
    if args.retain_opening_evidence and not args.active_policy:
        parser.error("--retain-opening-evidence requires --active-policy")
    client = Sam3Client(HttpRpcClient(args.sam), timeout_s=90)
    with args.output.open("x") as stream, TemporaryDirectory(prefix="pro2-recovery-") as temp:
        def record(event):
            print(json.dumps(event, default=float), file=stream, flush=True)

        run(args.fixture, client.segment, Path(temp), record, args.mode,
            args.automatic_observations or args.active_policy, args.active_policy,
            retain_opening_evidence=args.retain_opening_evidence)


if __name__ == "__main__":
    main()
