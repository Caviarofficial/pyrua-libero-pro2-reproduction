"""Certify separation only from calibrated, synchronized visible envelopes."""

from dataclasses import dataclass
from math import dist, isfinite


@dataclass(frozen=True)
class Envelope:
    center_m: tuple[float, float, float]
    radius_m: float
    error_m: float


@dataclass(frozen=True)
class EnvelopeObservation:
    frame: str
    clock: str
    stamp: int
    volumes: tuple[Envelope, ...]


@dataclass(frozen=True)
class Clearance:
    attached_to: tuple[str, ...] | None
    reason: str
    min_clearance_m: float | None = None


def valid(envelope):
    return (
        len(envelope.center_m) == 3
        and all(
            isfinite(value)
            for value in (*envelope.center_m, envelope.radius_m, envelope.error_m)
        )
        and envelope.radius_m > 0
        and envelope.error_m >= 0
    )


def certify_unheld(target, effectors, required):
    """Prove non-contact with each declared effector, given complete volume bounds.

    Overlap cannot establish contact. A missing effector, unknown clock or
    non-synchronized state leaves attachment unknown.
    """
    if not required or any(name not in effectors for name in required):
        return Clearance(None, "incomplete_effector_coverage")
    if target is None or not target.volumes or not target.frame or not target.clock:
        return Clearance(None, "target_envelope_unavailable")
    all_effectors = [effectors[name] for name in required]
    if any(
        (part.frame, part.clock, part.stamp)
        != (target.frame, target.clock, target.stamp)
        for part in all_effectors
    ):
        return Clearance(None, "unmatched_source_or_frame")
    if any(
        not part.volumes or not all(map(valid, part.volumes))
        for part in (target, *all_effectors)
    ):
        return Clearance(None, "invalid_envelope")
    minimum = min(
        dist(obj.center_m, grip.center_m)
        - obj.radius_m
        - grip.radius_m
        - obj.error_m
        - grip.error_m
        for obj in target.volumes
        for part in all_effectors
        for grip in part.volumes
    )
    if minimum <= 0:
        return Clearance(None, "envelopes_may_overlap", minimum)
    return Clearance((), "separated_from_all_effectors", minimum)
