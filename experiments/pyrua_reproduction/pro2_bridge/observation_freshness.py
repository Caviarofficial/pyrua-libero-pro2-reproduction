"""Check required capture stamps in a shared clock, without reading frame content."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Freshness:
    expired: tuple[str, ...]
    unknown: tuple[str, ...]


class ObservationFreshness:
    """Use a stream's declared maximum age and keep its newest trusted capture."""

    def __init__(self, max_age):
        self.max_age = dict(max_age)
        if any(not isfinite(age) or age < 0 for age in self.max_age.values()):
            raise ValueError("Capture age limits must be finite and nonnegative")
        self.latest = {}

    def observe(self, now, captures):
        for stream in self.max_age.keys() & captures.keys():
            stamp = captures[stream]
            if stamp is not None and isfinite(stamp) and stamp <= now:
                self.latest[stream] = max(stamp, self.latest.get(stream, stamp))

    def check(self, now, proposal, *, before_first_action=False):
        """Check the proposal at admission, then the health of its input streams."""
        expired, unknown = [], []
        for stream, age in self.max_age.items():
            origin = proposal.get(stream)
            stamp = origin if before_first_action else self.latest.get(stream)
            if (origin is None or not isfinite(origin) or origin > now
                    or stamp is None or stamp > now):
                unknown.append(stream)
            elif now - stamp > age:
                expired.append(stream)
        return Freshness(tuple(expired), tuple(unknown))
