"""Read-only evidence of an expected change between explicitly bound entities."""

from dataclasses import dataclass
from math import acos, dist, hypot, isfinite, pi


@dataclass(frozen=True)
class RelativeSample:
    entity: str
    reference: str
    clock: str
    stamp: float
    xyz_m: tuple[float, float, float]
    error_m: float


@dataclass(frozen=True)
class Effect:
    verdict: str
    reason: str
    distance_m: float | None = None
    angle_rad: float | None = None
    signed_change_m: float | None = None


def translation_effect(before, after, *, minimum_m, expected_change, direction=None):
    """Compare endpoint positions in the named reference's local axes.

    The adapter supplies an error bound including calibration and synchronization.
    This endpoint check cannot establish an event that occurred between captures.
    """
    if not isfinite(minimum_m) or minimum_m <= 0:
        raise ValueError("The effect requires a positive finite threshold")
    if before is None or after is None:
        return Effect("unknown", "missing_bound_sample")
    if (before.entity, before.reference, before.clock) != (after.entity, after.reference, after.clock):
        return Effect("unknown", "incomparable_identity_reference_or_clock")
    for sample in before, after:
        if (len(sample.xyz_m) != 3 or not all(isfinite(v) for v in (*sample.xyz_m, sample.stamp, sample.error_m))
                or sample.error_m < 0):
            return Effect("unknown", "invalid_measurement")
    if after.stamp <= before.stamp:
        return Effect("unknown", "nonadvancing_capture")
    displacement = dist(before.xyz_m, after.xyz_m)
    signed = None
    if direction is not None:
        if len(direction) != 3 or not all(isfinite(v) for v in direction) or hypot(*direction) == 0:
            raise ValueError("Expected a nonzero finite direction in the bound reference frame")
        norm = hypot(*direction)
        signed = sum((b-a)*v/norm for a, b, v in zip(before.xyz_m, after.xyz_m, direction))
    measured = displacement if signed is None else signed
    error = before.error_m + after.error_m
    if measured - error >= minimum_m:
        return Effect("supported" if expected_change else "contradicted", "measured_change",
                      displacement, signed_change_m=signed)
    if measured + error < minimum_m:
        return Effect("contradicted" if expected_change else "supported", "below_expected_change_threshold"
                      if signed is not None else "within_stability_bound", displacement, signed_change_m=signed)
    return Effect("unknown", "uncertainty_overlaps_boundary", displacement, signed_change_m=signed)


@dataclass(frozen=True)
class ObservedEvent:
    """An independently observed event, expressed in one source clock."""

    entity: str
    stamp: float


@dataclass(frozen=True)
class RelativeOrientation:
    entity: str
    reference: str
    clock: str
    stamp: float
    quaternion_xyzw: tuple[float, float, float, float]
    error_rad: float


def rotation_effect(before, after, *, minimum_rad, expected_change):
    """Evaluate relative angular displacement, independent of quaternion sign."""
    if not isfinite(minimum_rad) or not 0 < minimum_rad <= pi:
        raise ValueError("Expected a positive angular threshold up to pi")
    if before is None or after is None:
        return Effect("unknown", "missing_bound_orientation")
    if (before.entity, before.reference, before.clock) != (after.entity, after.reference, after.clock):
        return Effect("unknown", "incomparable_identity_reference_or_clock")
    unit = []
    for sample in (before, after):
        q = sample.quaternion_xyzw
        if (len(q) != 4 or not all(isfinite(v) for v in (*q, sample.stamp, sample.error_rad))
                or sample.error_rad < 0):
            return Effect("unknown", "invalid_orientation")
        magnitude = hypot(*q)
        if not isfinite(magnitude) or magnitude == 0:
            return Effect("unknown", "invalid_orientation")
        unit.append([v / magnitude for v in q])
    if after.stamp <= before.stamp:
        return Effect("unknown", "nonadvancing_capture")
    angle = 2 * acos(min(1., abs(sum(a * b for a, b in zip(*unit)))))
    error = before.error_rad + after.error_rad
    if angle - error >= minimum_rad:
        return Effect("supported" if expected_change else "contradicted", "measured_rotation",
                      angle_rad=angle)
    if angle + error < minimum_rad:
        return Effect("contradicted" if expected_change else "supported", "within_angular_stability_bound",
                      angle_rad=angle)
    return Effect("unknown", "angular_uncertainty_overlaps_boundary", angle_rad=angle)


def ordered_effect(expected, events, *, window, complete, exact=True):
    """Evaluate an exact event sequence, given an adapter's coverage assertion.

    Incomplete coverage can establish occurrence, but cannot prove absence
    or rule out additional events in an exact sequence.
    """
    start, end = window
    if not expected or not all(isfinite(t) for t in window) or end <= start:
        raise ValueError("Expected a nonempty sequence and a positive finite window")
    if not exact and len(expected) != 1:
        raise ValueError("An occurrence check requires exactly one target entity")
    if any(not isfinite(event.stamp) for event in events):
        return Effect("unknown", "invalid_event_timestamp")
    visible = tuple(event for event in events if start <= event.stamp <= end)
    if any(a.stamp >= b.stamp for a, b in zip(visible, visible[1:])):
        return Effect("unknown", "ambiguous_event_order")
    entities = tuple(event.entity for event in visible)
    if not exact and expected[0] in entities:
        return Effect("supported", "event_observed")
    if not complete:
        return Effect("unknown", "incomplete_event_window")
    if entities == tuple(expected):
        return Effect("supported", "sequence_observed")
    return Effect("contradicted", "complete_window_differs")
