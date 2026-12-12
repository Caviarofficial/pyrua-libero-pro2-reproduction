"""Run the upstream fixed replay through its host with shared model endpoints."""
import functools
import json
import os
from pathlib import Path
from pyrualean.hosts import rpent_libero as host

root = Path(os.environ["PYRUA_STUDY_ROOT"])
output = root / "replay-t2-s0-attempt3-shared"
if output.exists():
    raise SystemExit("Output exists")
host.boot = functools.partial(host.boot, vla_endpoint="http://127.0.0.1:19785",
                              sam3_endpoint="http://127.0.0.1:19786")
result = host.run_episode(root / "pyrua/examples/replay_object_swap_t2_s0.py",
                          host.Cell("libero_object_swap", 2, 0, cuda_device=0),
                          output, rpent_root=os.environ["RPENT_ROOT"])
print(json.dumps(result))
