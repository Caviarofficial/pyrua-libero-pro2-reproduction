"""Load evidence for a declared target and support, without actuator authority."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class LoadSample:
    support: str
    clock: str
    stamp: int
    force_n: float
    error_n: float


def load_relation(
    sample,
    *,
    support,
    clock,
    stamp,
    tare_n,
    empty_upper_n,
    expected_load_n,
    attribution,
):
    """Return independent support only when the load belongs to the target.

    'exclusive_target' must come from separate identity/occupancy evidence.
    An unassigned load can contradict an empty-support prediction, but it
    cannot confirm that the requested target is present.
    """
    if sample is None or (sample.support, sample.clock, sample.stamp) != (
        support,
        clock,
        stamp,
    ):
        return None, "missing_or_unsynchronized_load"
    if (
        not all(
            isfinite(x)
            for x in (
                sample.force_n,
                sample.error_n,
                tare_n,
                empty_upper_n,
                *expected_load_n,
            )
        )
        or sample.error_n < 0
        or not 0 <= empty_upper_n < expected_load_n[0] <= expected_load_n[1]
    ):
        return None, "invalid_load_bounds"
    net = sample.force_n - tare_n
    low, high = net - sample.error_n, net + sample.error_n
    if high <= empty_upper_n:
        return False, "no_sustained_load_at_support"
    if low >= expected_load_n[0] and high <= expected_load_n[1]:
        if attribution == "exclusive_target":
            return True, "target_load_matches_calibration"
        return None, "matching_load_without_target_attribution"
    return None, "load_overlaps_or_exceeds_expected_range"
