"""Explicit entry point for the independent observation freshness candidate."""

from functools import partial
import json
import os
import time
from unittest.mock import patch

from pyrualean import play
from pyrualean.hosts import rpent_libero

from . import model_play
from .freshness_bridge import FreshnessEnv, FreshnessExecution


def boot(cell, out_dir, **options):
    if any(key in os.environ for key in ("PYRUA_PRO2_CANDIDATE_MONITOR", "PYRUA_PRO2_CANDIDATE_ARM")):
        raise ValueError("Run the observation freshness candidate separately from ABC")
    log = out_dir / "pro2-events.jsonl"
    build = model_play.build_robot

    def record(event):
        with log.open("a") as stream:
            stream.write(json.dumps({"time_unix": time.time(), **event}) + "\n")

    def build_candidate(env, output_dir, *, memory, model, sam3_client):
        robot, toolkit = build(env, output_dir, memory=memory, model=model, sam3_client=sam3_client)
        FreshnessExecution.attach(env, model, toolkit)
        record({"event": "freshness_execution_enabled"})
        return robot, toolkit

    # The candidate process uses the existing boot path. Restore its factories
    # before returning; the separate baseline and ABC entry point is unchanged.
    with (patch.object(model_play, "LiberoEnv", partial(FreshnessEnv, record=record)),
          patch.object(model_play, "build_robot", build_candidate)):
        return model_play.boot(cell, out_dir, **options)


if __name__ == "__main__":
    rpent_libero.boot = boot
    raise SystemExit(play.main())
