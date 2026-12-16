"""Reserve the declared per-request ceiling before an authorized upstream POST."""
from dataclasses import dataclass, field


def authorized_cost(grant, limit_key):
    """Read an explicit spending choice, keeping missing fields invalid."""
    limit, ceiling = grant[limit_key], grant['per_request_ceiling_microdollars']
    if limit is None and ceiling is None:
        return None
    return CostEnvelope(limit, ceiling)


@dataclass
class CostEnvelope:
    """All amounts are estimated charge in microdollars at the declared tariff.

    The caller supplies a conservative upper bound from provider limits or
    a separately enforced quota. This class does not set a provider quota.
    The episode coordinator owns the lock around every method.
    """

    limit: int
    per_request_ceiling: int
    known: int = 0
    in_flight: set = field(default_factory=set)
    unknown: set = field(default_factory=set)
    invalid: bool = False

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in
               (self.limit, self.per_request_ceiling)):
            raise ValueError('Cost ceilings must be positive integer microdollars')

    def can_admit(self):
        reserved = self.per_request_ceiling * (len(self.in_flight) + 1)
        return not self.invalid and not self.unknown and self.known + reserved <= self.limit

    def admit(self, index):
        if not self.can_admit() or index in self.in_flight:
            raise ValueError('Request exceeds the reserved cost or duplicates an admission')
        self.in_flight.add(index)

    def settle(self, index, usage):
        self.in_flight.remove(index)
        if usage is None:
            self.unknown.add(index)
            return
        amount = usage.microdollars
        self.known += amount
        if amount > self.per_request_ceiling or self.known > self.limit:
            self.invalid = True
