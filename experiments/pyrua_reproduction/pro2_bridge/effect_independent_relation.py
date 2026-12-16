"""Read-only evidence that a released entity remains in a declared relation."""

from dataclasses import dataclass
from math import isfinite

from .effect_receipt import Effect


@dataclass(frozen=True)
class RelationObservation:
    entity: str
    reference: str
    clock: str
    stamp: float
    in_relation: bool | None
    attached_to: tuple[str, ...] | None
    # An empty tuple means every relevant effector was observed and none held the entity.
    # A missing or partial attachment observation is represented by None.


@dataclass(frozen=True)
class IndependentRelationReceipt:
    current: Effect
    evidence_stamp: float | None = None
    first_established_stamp: float | None = None
    first_regression_stamp: float | None = None


def independently_supported(sample):
    if sample.attached_to:
        return False, "still_attached"
    if sample.in_relation is False:
        return False, "relation_not_met"
    if sample.attached_to == () and sample.in_relation is True:
        return True, "independent_relation_persisted"
    return None, "relation_or_attachment_unobserved"


def independent_relation(samples, *, minimum_duration, maximum_gap):
    """Verify a sustained relation using source-clock observations already acquired.

    A gap resets the current run. Evidence of a past episode of stability can
    survive a gap, but its exact loss time cannot be inferred within that gap.
    """
    if not all(isfinite(v) and v > 0 for v in (minimum_duration, maximum_gap)):
        raise ValueError("Expected positive finite duration and capture gap")
    timeline = tuple(samples)
    if not timeline:
        return IndependentRelationReceipt(
            Effect("unknown", "missing_relation_observations")
        )
    binding = (timeline[0].entity, timeline[0].reference, timeline[0].clock)
    if any(
        (sample.entity, sample.reference, sample.clock) != binding
        for sample in timeline
    ):
        return IndependentRelationReceipt(
            Effect("unknown", "incomparable_identity_reference_or_clock")
        )
    if any(not isfinite(sample.stamp) for sample in timeline) or any(
        a.stamp >= b.stamp for a, b in zip(timeline, timeline[1:])
    ):
        return IndependentRelationReceipt(Effect("unknown", "nonadvancing_capture"))
    previous = None
    state = None
    run_start = None
    established = None
    regression = None
    current = Effect("unknown", "insufficient_consecutive_evidence")
    for sample in timeline:
        value, reason = independently_supported(sample)
        if value is None:
            run_start = None
            current = Effect("unknown", reason)
        else:
            if (
                previous is None
                or sample.stamp - previous > maximum_gap
                or value != state
                or run_start is None
            ):
                run_start = sample.stamp
            if sample.stamp - run_start < minimum_duration:
                current = Effect("unknown", "insufficient_consecutive_evidence")
            elif value:
                current = Effect("supported", reason)
                if established is None:
                    established = sample.stamp
            else:
                current = Effect("contradicted", reason)
                if established is not None and regression is None:
                    regression = sample.stamp
        previous, state = sample.stamp, value
    return IndependentRelationReceipt(
        current, timeline[-1].stamp, established, regression
    )
