"""Verify the 14 independent policy receipts and calculate matched diagnostics."""
import hashlib
import json
import math
import os
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("PI05_OUTPUT", Path(__file__).resolve().parent))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def values(row, field):
    return [entry[field] for entry in row["history"]]


def first_diff(left, right):
    return next((i * 5 for i, (a, b) in enumerate(zip(left, right)) if a != b), None)


def verify(key, settings, gate):
    path = OUT / (key.replace("/", "-") + ".json")
    r = read(path)
    assert r["row"] == key and r["model"] == "Pi0.5 only"
    assert r["initial_state_fingerprint"] == gate["rows"][key]["initial_state"]
    assert r["rng_seed"] == r["seed"] == settings["seed"] and r["init_state_id"] == settings["init_state_id"]
    assert r["episode_budget"] == settings["max_steps"] and r["steps"] <= r["episode_budget"]
    assert r["terminated"] != r["truncated"] and (not r["success"] or r["terminated"])
    if r["truncated"]:
        assert r["steps"] == r["episode_budget"]
    assert bool(all(r["goal_changes"][-1]["satisfied"])) == r["success"]
    history = r["history"]
    assert len(history) == r["policy_calls"] == math.ceil(r["steps"] / 5)
    assert sum(map(len, values(r, "executed"))) == r["steps"]
    for i, h in enumerate(history):
        assert h["step"] == 5 * i and len(h["raw_actions"]) == 5
        assert len(h["executed"]) == min(5, r["steps"] - h["step"])
        assert all(len(a) == 7 and all(math.isfinite(v) for v in a) for a in h["raw_actions"])
        assert set(h["input_sha256"]) == {"main_images", "wrist_images", "states"}
    assert r["runtime"]["checkpoint_sha256"] == "4d9089c941793f170b625c2ed0ac7a3aa09b6f103e52dbbc82e67301529d6683"
    load = r["runtime"]["load_audit"]
    assert not load["unexpected_keys"] and all(load["loaded_aliases"][k] for k in load["missing_keys"])
    assert r["sensor_audit"]["case_id"] == settings["case_id"]
    return r, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    keys = (KIT / "focus-14.txt").read_text().splitlines()
    plan = {r["id"]: r for r in read(KIT / "全清单6752.json")["runs"]}
    gate = read(KIT / "focus-evidence/gate.json")
    rows, checks = {}, {}
    for key in keys:
        rows[key], checks[key] = verify(key, plan[key], gate)
    assert len(keys) == len(rows) == 14
    pairs = []
    for key, r in rows.items():
        if key.endswith("/BASE"):
            continue
        base = rows[key.rsplit("/", 1)[0] + "/BASE"]
        assert r["initial_state_fingerprint"] == base["initial_state_fingerprint"]
        assert r["task"] == base["task"] and r["rng_seed"] == base["rng_seed"]
        pair = {"row": key, "base_success": base["success"], "success": r["success"],
                "base_steps": base["steps"], "steps": r["steps"],
                "trigger_step": r["sensor_audit"]["trigger_step"],
                "policy_calls": r["policy_calls"], "official_goals": r["goal_predicates"],
                "goal_changes": r["goal_changes"], "base_goal_changes": base["goal_changes"]}
        for field in ("main_images", "wrist_images", "states"):
            extract = lambda row: [h["input_sha256"][field] for h in row["history"]]
            pair["first_different_" + field] = first_diff(extract(base), extract(r))
        pair["first_different_raw_action"] = first_diff(values(base, "raw_actions"), values(r, "raw_actions"))
        pairs.append(pair)
    report = {"scope": "Pi0.5 only", "episodes": len(rows), "policy_calls": sum(r["policy_calls"] for r in rows.values()),
              "steps": sum(r["steps"] for r in rows.values()), "pairs": pairs, "receipt_sha256": checks}
    target = OUT / "verified.json"
    if target.exists():
        if read(target) != report:
            raise ValueError("Receipts differ from the recorded summary or SHA-256 values")
    else:
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Verified", report["episodes"], "episodes,", len(pairs), "paired comparisons,", report["policy_calls"], "policy calls")


if __name__ == "__main__":
    main()
