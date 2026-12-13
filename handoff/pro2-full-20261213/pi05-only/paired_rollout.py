"""Closed-loop Pi0.5 diagnostic on the qualified, manifest-bound Pro2 scenes."""
import argparse
import ast
import base64
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
from catalog_server import CatalogDualAdapter
from libero_remote.environment.task_manifest import TaskManifest
from experiments.pyrua_reproduction.pro2_bridge.client import LiberoEnv
from experiments.pyrua_reproduction.pro2_bridge.heldout_acceptance import open_env
from experiments.pyrua_reproduction.pro2_bridge.perturbation_check import perturbation

OUT = Path(os.environ["PI05_OUTPUT"])
ROOT = Path(os.environ["FOCUS_REPO"])
HANDOFF = ROOT / "handoff/pro2-full-20261213"
BRIDGE = ROOT / "experiments/pyrua_reproduction/pro2_bridge"
MANIFEST = TaskManifest.load(os.environ["LIBERO_REMOTE_TASK_MANIFEST"])


def load_pure_function(path, name):
    # Only the pure function can run on the simulator's separate Python 3.8 runtime.
    parsed = ast.parse(path.read_text())
    function, = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == name]
    scope = {"np": np, "math": math}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


quat_module = types.ModuleType("rlinf.envs.libero.utils")
quat_module.quat2axisangle = load_pure_function(
    Path(os.environ["FROZEN_LIBERO_UTILS"]), "quat2axisangle")
sys.modules[quat_module.__name__] = quat_module
bound_actions = load_pure_function(BRIDGE / "vla.py", "bound_vla_actions")


def receive(process):
    while True:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("Pi0.5 process closed its stream")
        if line.startswith(b"PI05_REPLY "):
            return json.loads(line[len(b"PI05_REPLY "):])
        print(line.decode(errors="replace").strip(), file=sys.stderr, flush=True)


def policy_sample(facade):
    obs = facade.policy_observation()
    arrays = {k: obs[k] for k in ("main_images", "wrist_images", "states")}
    digests = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), digests


def run(row, expected, process, version, probe=False):
    adapter = CatalogDualAdapter()
    try:
        reply = open_env(adapter, MANIFEST, row)
        fingerprint = reply["environment_reproducibility"]["initial_state_fingerprint"]
        if fingerprint != expected:
            raise RuntimeError("Initial state differs from the qualified row")
        facade = LiberoEnv(None, native_policy_inputs=True)
        facade.observation = reply["observation"]
        facade.language = reply["language_instruction"]
        schema = reply["action_schema"]
        history, steps = [], 0
        world = adapter._env.env
        goals = world.parsed_problem["goal_state"]
        goal_changes = []

        def observe_goals():
            states = [bool(world._eval_predicate(g)) for g in goals]
            if not goal_changes or goal_changes[-1]["satisfied"] != states:
                goal_changes.append({"step": steps, "satisfied": states})

        def observe_motion():
            frame = {"step": steps, "eef_xyz": np.asarray(facade.observation["robot0_eef_pos"]).tolist()}
            if row["suite"] == "libero_object" and row["base_task_id"] == 1:
                frame["cream_cheese_xyz"] = np.asarray(perturbation._entity_pose(world, "cream_cheese_1")[0]).tolist()
            return frame

        observe_goals()
        if probe:
            sample, digests = policy_sample(facade)
            return {"id": row["id"], "fingerprint": fingerprint, "sample": sample, "input_sha256": digests, "task": facade.language,
                    "step": 0, "seed": row["seed"], "schema": schema}
        while steps < row["max_steps"]:
            sample, digests = policy_sample(facade)
            message = {"step": steps, "seed": row["seed"], "task": facade.language, "sample": sample}
            process.stdin.write((json.dumps(message) + "\n").encode())
            process.stdin.flush()
            proposal = receive(process)
            if proposal["step"] != steps:
                raise RuntimeError("Policy step mismatch")
            bounded, audit = bound_actions(proposal["actions"], schema)
            entry = {"step": steps, "raw_actions": proposal["actions"], "clipping": audit, "executed": []}
            entry["input_sha256"] = digests
            entry["observed_motion"] = observe_motion()
            history.append(entry)
            for action in bounded:
                reply = adapter.step(action)
                steps += 1
                entry["executed"].append(action.tolist())
                if reply["worker_step_index"] != steps:
                    raise RuntimeError("Simulator and controller step counts differ")
                facade.observation = reply["observation"]
                observe_goals()
                if reply["terminated"] or reply["truncated"]:
                    return {"model": "Pi0.5 only", "row": row["id"], "seed": row["seed"],
                            "init_state_id": row["init_state_id"], "initial_state_fingerprint": fingerprint,
                            "task": facade.language, "runtime": version, "rng_seed": row["seed"],
                            "episode_budget": row["max_steps"], "steps": steps, "policy_calls": len(history),
                            "success": bool(reply["success"]), "terminated": bool(reply["terminated"]),
                            "truncated": bool(reply["truncated"]), "sensor_audit": reply["sensor_audit"],
                            "goal_predicates": goals, "goal_changes": goal_changes,
                            "final_motion": observe_motion(), "history": history}
        raise RuntimeError("No official terminal verdict within the budget")
    finally:
        adapter.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--policy-command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gate = json.loads((HANDOFF / "focus-evidence/gate.json").read_text())
    rows = {row["id"]: row for row in json.loads((HANDOFF / "全清单6752.json").read_text())["runs"]}
    keys = (HANDOFF / "focus-14.txt").read_text().splitlines()
    first = [k for k in keys if k.startswith("libero_object/") and k.split("/")[-1] in ("BASE", "D07")]
    keys = first + [k for k in keys if k not in first] if args.all else first
    if args.probe:
        sample = run(rows[keys[0]], gate["rows"][keys[0]]["initial_state"], None, None, True)
        (OUT / "probe-s142.json").write_text(json.dumps(sample))
        print("Matched simulator input", sample["id"], sample["fingerprint"], flush=True)
        return
    if not args.policy_command:
        parser.error("Pass --policy-command followed by the policy process command")
    command = args.policy_command
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            version = receive(process)
            if not version.get("ready"):
                raise RuntimeError(str(version))
            for key in keys:
                receipt = OUT / (key.replace("/", "-") + ".json")
                if receipt.exists():
                    old = json.loads(receipt.read_text())
                    if old["row"] != key or not (old["terminated"] or old["truncated"]):
                        raise RuntimeError("Invalid existing receipt")
                    continue
                result = run(rows[key], gate["rows"][key]["initial_state"], process, version)
                tmp = receipt.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, indent=2) + "\n")
                tmp.replace(receipt)
                print(key, result["success"], result["steps"], result["policy_calls"], flush=True)
        finally:
            process.stdin.close()


if __name__ == "__main__":
    main()
