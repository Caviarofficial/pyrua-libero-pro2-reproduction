"""Capture tool execution and independently measured effects without modifying responses."""

from dataclasses import asdict, dataclass
from itertools import count
import logging
from math import dist, isfinite

from .effect_receipt import Effect, RelativeOrientation, RelativeSample, rotation_effect, translation_effect

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PositionRequest:
    entity: str
    reference: str
    target_m: tuple[float, float, float]
    tolerance_m: float


@dataclass(frozen=True)
class PositionObservation:
    entity: str
    reference: str
    source_step: int
    xyz_m: tuple[float, float, float]
    error_m: float


@dataclass(frozen=True)
class RelativeEffectRequest:
    """A robot adapter's explicit relation and pre-dispatch measurement."""

    before: RelativeSample
    minimum_m: float
    expected_change: bool
    direction: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class RelativeRotationRequest:
    before: RelativeOrientation
    minimum_rad: float
    expected_change: bool


@dataclass(frozen=True)
class UnavailableEffectRequest:
    entity: str
    reference: str
    reason: str


def position_effect(request, measured, started):
    if measured is None or measured.source_step <= started:
        return Effect("unknown", "no_new_endpoint_observation")
    if (request.entity, request.reference) != (measured.entity, measured.reference):
        return Effect("unknown", "incomparable_identity_or_reference")
    if (len(measured.xyz_m) != 3 or not all(isfinite(v) for v in (*measured.xyz_m, measured.error_m))
            or measured.error_m < 0):
        return Effect("unknown", "invalid_measurement")
    residual = dist(request.target_m, measured.xyz_m)
    if residual - measured.error_m >= request.tolerance_m:
        return Effect("contradicted", "outside_position_tolerance", residual)
    if residual + measured.error_m < request.tolerance_m:
        return Effect("supported", "inside_position_tolerance", residual)
    return Effect("unknown", "uncertainty_overlaps_boundary", residual)


def assess_request(request, measured, started):
    if isinstance(request, UnavailableEffectRequest):
        return Effect("unknown", request.reason)
    if isinstance(measured, UnavailableEffectRequest):
        return Effect("unknown", measured.reason)
    if isinstance(request, RelativeEffectRequest):
        return translation_effect(request.before, measured, minimum_m=request.minimum_m,
                                  expected_change=request.expected_change, direction=request.direction)
    if isinstance(request, RelativeRotationRequest):
        return rotation_effect(request.before, measured, minimum_rad=request.minimum_rad,
                               expected_change=request.expected_change)
    if isinstance(request, PositionRequest):
        return position_effect(request, measured, started)
    return Effect("unknown", "no_explicit_effect_binding")


class EffectFeedback:
    """Pass new object contradictions to the next existing planner reply."""

    def __init__(self):
        self.seen = set()
        self.pending = []

    def record(self, row):
        request = row["request"]
        if not request or "before" not in request or row["effect"]["verdict"] != "contradicted":
            return
        before, after = request["before"], row["observation"]
        threshold = "minimum_m" if "minimum_m" in request else "minimum_rad"
        key = (before["entity"], before["reference"], before["clock"], before["stamp"], after["stamp"],
               threshold, request[threshold], request["expected_change"],
               tuple(request.get("direction") or ()))
        if key in self.seen:
            return
        self.seen.add(key)
        self.pending.append({"call_id": row["call_id"], "tool": row["tool"], "entity": before["entity"],
                             "reference": before["reference"], "source_stamps": [before["stamp"], after["stamp"]],
                             "expected_change": request["expected_change"], threshold: request[threshold],
                             **row["effect"]})

    def attach_to(self, result):
        if self.pending:
            result.result["effect_feedback"] = self.pending
            self.pending = []
        return result


def attach_effect_shadow(toolkit, *, prepare, observe, step, record):
    """Snapshot explicit intent before dispatch and keep the original response object."""
    execute = toolkit.execute_tool
    sequence = count(1)

    def wrapped(name, arguments):
        call_id, started = next(sequence), step()
        try:
            request = prepare(name, arguments)
        except Exception:
            logger.exception("Effect intent unavailable for %s", name)
            request = None
        result = execute(name, arguments)
        try:
            finished = step()
            measured = observe(request) if request is not None and not isinstance(
                request, UnavailableEffectRequest) else None
            effect = assess_request(request, measured, started)
            payload = getattr(result, "result", None)
            raw_fields = {key: payload[key] for key in ("success", "interrupted", "error", "terminated", "truncated")
                          if isinstance(payload, dict) and key in payload}
            record({"call_id": call_id, "tool": name, "request": asdict(request) if request else None,
                    "dispatch_start": started, "dispatch_return": finished, "tool_fields": raw_fields,
                    "observation": asdict(measured) if measured and not isinstance(
                        measured, UnavailableEffectRequest) else None, "effect": asdict(effect)})
        except Exception:
            logger.exception("Effect record unavailable for %s", name)
        return result

    toolkit.execute_tool = wrapped
