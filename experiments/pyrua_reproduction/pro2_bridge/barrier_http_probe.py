"""No-model replay of a placement interlock through real official HTTP and PyRUA cells."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyrualean.arms import ArmToolkit
from rpent.memory import MemoryManager
from rpent.robots.components.sam3_client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .action_barrier import ActionBarrier, CandidateActionBlocked, GoalCheck
from .client import LiberoEnv
from .container_geometry import basket_rim
from .dynamic_1024 import AuditedRemote
from .host import build_robot
from .placement_tracking import BasketReferenceVerifier, estimate_basket
from .sensor import camera_frame


def fixture_measure(observation, archived, mask_path):
    with np.load(archived, allow_pickle=False) as expected, np.load(
            mask_path, allow_pickle=False) as mask:
        rgb, _, metadata = camera_frame(observation, "agentview", policy=True)
        raster, _, metadata_expected = camera_frame(expected, "agentview", policy=True)
        delta = np.abs(rgb.astype(np.int16) - raster.astype(np.int16))
        if (metadata["frame_step"] != metadata_expected["frame_step"]
                or np.count_nonzero(np.any(delta, axis=-1)) > 16 or delta.max() > 1):
            raise ValueError("Cannot reuse offline segmentation for a different source image")
        measured = basket_rim(observation, "agentview", mask["mask"], policy=True)
        if "center_xy" not in measured:
            raise ValueError(measured)
        return np.array(measured["center_xy"])


def qualify(url, root, masks, variant, output_dir, segment=None):
    steps = sorted(root.glob(f"{variant}-*.npz"))[:2]
    before_path, after_path = steps
    before_step, after_step = [int(f.stem.rsplit("-", 1)[-1]) for f in steps]
    fixed = json.loads((root / "fixed-actions.json").read_text())
    events = []
    old_center = None
    reference = None
    live_check = None
    measured_displacement = None
    arm_verified_step = None

    def verify(observation, revision, step):
        nonlocal measured_displacement
        if live_check is not None:
            decision = live_check(observation, revision, step)
            if events and events[-1]["event"] == "candidate_basket_resegmented":
                measured_displacement = events[-1].get("displacement_m")
            return decision
        if step == arm_verified_step:
            current = fixture_measure(observation, after_path,
                                      masks / f"{root.name}-{after_path.stem}.npz")
            measured_displacement = float(np.linalg.norm(current - old_center))
            if measured_displacement > .06:
                return GoalCheck(revision, False, "visible basket moved", step)
        return GoalCheck(revision, True, "reference position verified", step)

    remote = AuditedRemote(url)
    barrier = ActionBarrier(verify, events.append)
    env = LiberoEnv(remote, native_policy_inputs=True, action_barrier=barrier,
                    suite="libero_object", task_id=1, seed=142, init_state_id=0,
                    variant=variant, control_mode="relative",
                    camera_width=1024, camera_height=1024, max_steps=280)
    robot, toolkit = build_robot(env, output_dir / "artifacts",
        memory=MemoryManager(root=output_dir / "memory", memory_access="read_only"))
    try:
        for n, action in enumerate(fixed[:after_step], 1):
            env.step(action)
            if n == before_step:
                if segment is None:
                    old_center = fixture_measure(env.observation, before_path,
                                                 masks / f"{root.name}-{before_path.stem}.npz")
                else:
                    reference = estimate_basket(env.observation, n, segment)
                    assert reference is not None, "Could not localize the basket on the live reference image"
                    live_check = BasketReferenceVerifier(reference, segment, events.append)
        assert (old_center is not None or reference is not None) and remote.next_step_index == after_step
        arm_verified_step = remote.next_step_index
        barrier.arm(1)
        arm = ArmToolkit(robot, arm="cells", workspace=output_dir / "workspace",
                         feedback="pure", images="none")
        if variant == "BASE":
            arm.execute_tool("python", {"code": "robo.release(max_steps=2)"})
            assert remote.next_step_index == after_step + 2
            assert not events
            if segment is None:
                assert measured_displacement < .006
        else:
            xyz = env.observation["robot0_eef_pos"].tolist()
            shifted = [xyz[0] + .04, xyz[1], xyz[2]]
            # Model-generated code may catch the first tool error. The latch
            # must still reject the other two channels, even in a later cell.
            code = ("for operation in [lambda: robo.release(max_steps=2), "
                    "lambda: robo.set_gripper(gripper=-1, steps=2), "
                    f"lambda: robo.move_to({shifted!r}, gripper=-1, max_steps=2)]:\n"
                    "    try:\n        operation()\n    except Exception:\n        pass\n")
            arm.execute_tool("python", {"code": code})
            assert remote.next_step_index == after_step and not env.terminated and not env.truncated
            def withheld():
                return [e for e in events if e["event"] == "candidate_withheld_action"]
            assert [e["primitive"] for e in withheld()] == ["release", "set_gripper", "move_to"], events
            feedback = arm.execute_tool("python", {"code": "robo.release(max_steps=2)"})
            assert "visible basket moved" in str(feedback)
            assert remote.next_step_index == after_step and len(withheld()) == 4
            try:
                env.chunk_step([[0, 0, 0, 0, 0, 0, -1]] * 5)
            except CandidateActionBlocked:
                pass
            else:
                raise AssertionError("Action chunk bypassed the placement latch")
            assert remote.next_step_index == after_step and len(withheld()) == 5
            # A holding action is still permitted so the planner can reposition.
            arm.execute_tool("python", {"code": "robo.set_gripper(gripper=1, steps=1)"})
            assert remote.next_step_index == after_step + 1
            assert not barrier.replace_goal(GoalCheck(2, True, "stale", after_step),
                                            remote.next_step_index)
        return {"variant": variant, "basket_displacement_m": measured_displacement,
                "live_segmentation": segment is not None,
                "observation_before_release": after_step,
                "official_step_after_checks": remote.next_step_index,
                "session_id": remote.session_id, "episode_id": remote.episode_id,
                "events": events, "terminated": env.terminated, "truncated": env.truncated}
    finally:
        try:
            toolkit.close()
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("masks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sam")
    args = parser.parse_args()
    segment = Sam3Client(HttpRpcClient(args.sam), timeout_s=90).segment if args.sam else None
    with TemporaryDirectory(prefix="pro2-barrier-workspace-") as temp:
        results = [qualify(os.environ["PYRUA_PRO2_URL"], args.fixture, args.masks,
                           variant, Path(temp) / variant, segment) for variant in ("BASE", "D02")]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
