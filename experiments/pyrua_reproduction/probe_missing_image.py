"""Reproduce missing camera feedback using the upstream fake backend."""
import importlib.util
import json
import tempfile
from pathlib import Path
from pyrualean import LiberoRobot
from pyrualean.arms import ArmToolkit

upstream = Path("/tmp/pyrua-plan-pdMYpe/upstream")
spec = importlib.util.spec_from_file_location("upstream_fixtures", upstream / "tests/conftest.py")
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)

class MissingWristBackend(fixtures.FakeLiberoBackend):
    def artifact(self, name, step=-1):
        if name == "wrist_high.png":
            raise FileNotFoundError("injected missing wrist image")
        return super().artifact(name, step)

with tempfile.TemporaryDirectory() as workspace:
    backend = MissingWristBackend()
    toolkit = ArmToolkit(LiberoRobot(backend), arm="cells", workspace=Path(workspace),
                         images="on-demand", feedback="pure")
    result = toolkit.execute_tool("python", {"code": "robo.show('wrist')"})
    record = {
        "kind": "injected_backend_failure",
        "requested_camera": "wrist",
        "received_images": len(result.images),
        "feedback": result.result,
        "environment_actions": len(backend.calls),
        "interpretation": "Controlled interface diagnostic only; natural frequency requires online episodes.",
    }
    assert not result.images
    assert "display_errors" not in result.result
    print(json.dumps(record, indent=2))
