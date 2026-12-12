"""Execute the preallocated development rows serially, retaining every attempt."""
import json
import os
import shutil
import subprocess
from pathlib import Path

directory = Path(__file__).resolve().parent
root = Path(os.environ["PYRUA_STUDY_ROOT"])
python = os.environ["PYRUA_PYTHON"]
allocation = json.loads((directory / "allocation.json").read_text())
rows = [row for row in allocation["rows"] if row["split"] == "development"]
guides = root / "smoke-B-t7-s2-attempt1/workspace/guides"
os.environ["CODEX_HOME"] = "/tmp/pyrua-execution-codex-home"
records = []
for index, row in enumerate(rows):
    name = f'{index:02d}-{row["arm"]}-{row["suite"]}-t{row["task"]}-s{row["seed"]}'
    output = root / "development" / name
    attempt = root / "development" / (name + ".attempt.json")
    attempt.parent.mkdir(exist_ok=True)
    if attempt.exists():
        previous = json.loads(attempt.read_text())
        if previous.get("returncode") == 0 or previous.get("reviewed_completion") == "completed_with_recovered_transport_error":
            records.append(previous)
            continue
        raise SystemExit(f"Inspect existing unsuccessful attempt: {attempt}")
    if output.exists():
        raise SystemExit(f"Unfinished output requires inspection: {output}")
    common = ["--robot", "libero", "--suite", row["suite"], "--task", str(row["task"]),
              "--seed", str(row["seed"]), "--model", "gpt-6-astra", "--cuda-device", "0",
              "--vla-endpoint", "http://127.0.0.1:19785",
              "--sam3-endpoint", "http://127.0.0.1:19786", "--max-turns", "40"]
    if row["arm"] == "B":
        command = [python, "-m", "pyrualean", "play", "--arm", "cells", "--runtime", "codex",
                   *common, "--reasoning", "high", "--guides", "--images", "on-demand",
                   "--feedback", "pure", "--budget-s", "7200",
                   "--codex-bin", "/usr/lib/chatgpt/resources/codex",
                   "--codex-home", os.environ["CODEX_HOME"], "--out", str(output)]
    else:
        memory = root / "development-memory" / name
        (memory / "global").mkdir(parents=True)
        (memory / "MEMORY.md").touch()
        for guide in guides.glob("*.md"):
            shutil.copyfile(guide, memory / "global" / guide.name)
        command = [python, "-m", "rpent.cli.main", *common, "--reasoning-effort", "high",
                   "--planner", "codex", "--planner-timeout-s", "7200",
                   "--memory-profile", "local", "--memory-dir", str(memory),
                   "--output-dir", str(output)]
    record = {"index": index, **row, "command": command, "output": str(output),
              "requested_model": "gpt-6-astra", "backend_identity": "unverified",
              "returncode": None}
    attempt.write_text(json.dumps(record, indent=2) + "\n")
    with attempt.with_suffix(".log").open("w") as log:
        run = subprocess.run(command, cwd=os.environ["RPENT_ROOT"],
                             stdout=log, stderr=subprocess.STDOUT)
    record["returncode"] = run.returncode
    attempt.write_text(json.dumps(record, indent=2) + "\n")
    records.append(record)
    (root / "development-progress.json").write_text(json.dumps(records, indent=2) + "\n")
    if run.returncode:
        raise SystemExit(f"Inspect failed run before continuing: {name}")
    if index % 2 == 1:
        from PIL import Image, ImageChops
        previous = Path(records[-2]["output"])
        comparison = {}
        for camera in ["agentview_high.png", "wrist_high.png"]:
            paths = [sorted((path / camera).glob("*.png"))[0] for path in [previous, output]]
            with Image.open(paths[0]) as left, Image.open(paths[1]) as right:
                comparison[camera] = left.size == right.size and ImageChops.difference(left.convert("RGB"), right.convert("RGB")).getbbox() is None
        (output.parent / (name + ".initial-comparison.json")).write_text(json.dumps(comparison, indent=2) + "\n")
        if not all(comparison.values()):
            raise SystemExit(f"Initial camera mismatch requires inspection: {name}")
