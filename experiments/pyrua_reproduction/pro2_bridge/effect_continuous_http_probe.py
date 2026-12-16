"""Exercise continuous effect capture through the official dual-resolution HTTP worker."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pyrualean.arms import ArmToolkit
from pyrualean.hosts.common import RpentBackend
from pyrualean.libero import LiberoRobot
from pyrualean.mcp_server import _result_to_mcp
from .effect_play import boot
from .effect_feedback_play import feedback_arm
from .effect_shadow import EffectFeedback


def move_to_trigger_freeze(remote):
    step = remote.step

    def scripted(action):
        index = remote.next_step_index
        if index < 26:
            action = [.47, .57, -.49, 0, 0, 0, -1]
        elif index < 48:
            sign = 1 if index // 8 % 2 == 0 else -1
            action = [0, sign * .18, 0, 0, 0, sign * .10, -1]
        return step(action)

    remote.step = scripted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Local official dual-resolution worker")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ.update(
        PYRUA_PRO2_URL=args.url,
        PYRUA_PRO2_NATIVE_POLICY="1",
        PYRUA_PRO2_INIT_STATE_ID="0",
        PYRUA_PRO2_MAX_STEPS="51",
    )
    result = []
    for condition, feedback_on in [("BASE", False), ("BASE", True), ("D10", True)]:
        os.environ["PYRUA_PRO2_VARIANT"] = condition
        feedback = EffectFeedback() if feedback_on else None
        with TemporaryDirectory() as location:
            out = Path(location)
            toolkit, _ = boot(
                SimpleNamespace(suite="libero_spatial", task=0, seed=142),
                out,
                vla_endpoint="http://127.0.0.1:9",
                sam3_endpoint="http://127.0.0.1:9",
                expose_binding=True,
                continuous_effect=True,
                on_receipt=feedback.record if feedback else None,
            )
            try:
                remote = toolkit.primitives.env.remote
                if condition == "D10":
                    move_to_trigger_freeze(remote)
                robo = LiberoRobot(RpentBackend(toolkit))
                arm = feedback_arm(ArmToolkit, feedback)(
                    robo,
                    arm="cells",
                    workspace=out / "scratch",
                    images="none",
                    feedback="pure",
                )

                def run(code):
                    reply = arm.execute_tool("python", {"code": code})
                    blocks, err = _result_to_mcp(reply)
                    assert not err and "exception" not in reply.result, reply.result
                    return json.loads(blocks[0].text)

                def bound(steps):
                    return run(
                        "assert robo.bind_effect('set_gripper','red carton','fixed stove',(546,742),(454,522),"
                        " frame=robo.effect_frame(),minimum_m=.04,expected_change=True)\n"
                        f"robo.set_gripper(-1, steps={steps})"
                    )

                run("robo.set_gripper(-1, steps=2)")
                before = bound(3)
                run("robo.set_gripper(-1, steps=15)")
                crossing = bound(5)
                is_stale = condition == "D10"
                expired = run(f"assert (robo.effect_frame() is None) == {is_stale}\n"
                              "robo.set_gripper(-1, steps=23)")
                after = bound(3)
                rows = [
                    json.loads(line)
                    for line in (out / "effect-shadow.jsonl").read_text().splitlines()
                ]
                events = [
                    json.loads(line)
                    for line in (out / "pro2-events.jsonl").read_text().splitlines()
                ]
                trace = [x for x in events if x["event"] == "observation"]
                official_events = next((x["audit"]["events"] for x in reversed(trace) if x["audit"]), [])
                terminal = remote.result()
                bound_rows = [x for x in rows if x["request"] is not None]
                verdicts = [
                    (x["effect"]["verdict"], x["effect"]["reason"]) for x in bound_rows
                ]
                print(
                    condition,
                    feedback_on,
                    verdicts,
                    [(x["dispatch_start"], x["dispatch_return"]) for x in rows],
                    flush=True,
                )
                expected = [
                    "contradicted",
                    ("unknown" if condition == "D10" else "contradicted"),
                    "contradicted",
                ]
                assert [v[0] for v in verdicts] == expected, (verdicts, expected)
                if condition == "D10":
                    assert verdicts[1][1] == "nonconsecutive_source_capture"
                    assert any(event["case_id"] == "D10" and event["event"] == "frame_freeze"
                               for event in official_events)
                assert [
                    "effect_feedback" in r for r in (before, crossing, expired, after)
                ] == [
                    feedback_on,
                    feedback_on and condition == "BASE",
                    False,
                    feedback_on,
                ]
                result.append(
                    dict(
                        condition=condition,
                        feedback=feedback_on,
                        fixture="fixed moving open gripper" if condition == "D10" else "fixed open gripper",
                        official_events=official_events,
                        rows=rows,
                        initial_fingerprint=trace[0]["reproducibility"][
                            "initial_state_fingerprint"
                        ],
                        trace=[
                            {k: x[k] for k in ("step", "eef_pos", "images", "frames")}
                            for x in trace
                        ],
                        official_terminal={
                            k: terminal[k]
                            for k in ("step_count", "success", "truncated")
                        },
                    )
                )
            finally:
                toolkit.close()
    assert (
        result[0]["initial_fingerprint"]
        == result[1]["initial_fingerprint"]
        == result[2]["initial_fingerprint"]
    )
    assert result[0]["trace"] == result[1]["trace"]
    assert (
        result[0]["official_terminal"]
        == result[1]["official_terminal"]
        == result[2]["official_terminal"]
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
