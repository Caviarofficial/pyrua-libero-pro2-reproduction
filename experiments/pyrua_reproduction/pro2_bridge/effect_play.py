"""Opt-in Pro2.0 tool-side effect logging with the unchanged base policy."""

import json
from math import isfinite
import os

from pyrualean import play
from pyrualean.hosts import rpent_libero

from . import model_play
from .effect_shadow import PositionObservation, PositionRequest, attach_effect_shadow


def prepare_position(name, args):
    # This tool explicitly names the tool endpoint and world-frame XYZ.
    # A grasp text prompt supplies no stable visual instance reference.
    target = args.get("xyz")
    tolerance = args.get("tol", .012)
    if (name != "move_to" or not isinstance(target, (list, tuple)) or len(target) != 3
            or not isinstance(tolerance, (float, int)) or not isfinite(tolerance) or tolerance <= 0):
        return None
    try:
        xyz_m = tuple(float(v) for v in target)
    except (TypeError, ValueError):
        return None
    if not all(isfinite(v) for v in xyz_m):
        return None
    return PositionRequest("tool_endpoint", "sim_world", xyz_m, tolerance)


def boot(cell, out_dir, *, on_receipt=None, relative_adapter=None, expose_binding=False,
         continuous_effect=False, **options):
    if any(key in os.environ for key in ("PYRUA_PRO2_CANDIDATE_MONITOR", "PYRUA_PRO2_CANDIDATE_ARM")):
        raise ValueError("Use the effect shadow entry point separately from ABC")
    if continuous_effect:
        from .effect_pro2_rgbd import EffectCaptureEnv

        if not expose_binding:
            raise ValueError("Continuous effect tracking requires explicit landmark bindings")
        options["env_factory"] = EffectCaptureEnv
    toolkit, daemons = model_play.boot(cell, out_dir, **options)
    env = toolkit.primitives.env
    if expose_binding:
        from .effect_pro2_rgbd import OneShotEffectBinding

        if relative_adapter is not None:
            raise ValueError("Use either the caller binding or an injected adapter")
        relative_adapter = OneShotEffectBinding(env)
        toolkit.effect_binding = relative_adapter
        if continuous_effect:
            env.effect_binding = relative_adapter

    def prepare(name, arguments):
        if relative_adapter is not None:
            request = relative_adapter.prepare(name, arguments, env.observation)
            if request is not None:
                return request
        return prepare_position(name, arguments)

    def observe(request):
        if not isinstance(request, PositionRequest):
            return relative_adapter.observe(request, env.observation)
        # Use the delivered observation and its HTTP receipt, never audit state.
        raw = env.observation
        if raw is None or "robot0_eef_pos" not in raw:
            return None
        return PositionObservation(request.entity, request.reference, env.remote.next_step_index,
                                   tuple(float(v) for v in raw["robot0_eef_pos"]), 0.0)

    def record(event):
        with (out_dir / "effect-shadow.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        if on_receipt is not None:
            on_receipt(event)

    attach_effect_shadow(toolkit, prepare=prepare, observe=observe,
                         step=lambda: env.remote.next_step_index, record=record)
    return toolkit, daemons


if __name__ == "__main__":
    rpent_libero.boot = boot
    raise SystemExit(play.main())
