"""Portable action provenance and strictly read-only evidence contracts."""
from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class ActionReceipt:
    episode: int
    cell: int
    action: int
    tool: str
    observation_before: int
    observation_after: int
    step_start: int
    step_end: int
    target: str | None

    def __post_init__(self):
        if self.step_end < self.step_start or self.observation_after < self.observation_before:
            raise ValueError("Receipt lineage must advance monotonically")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class VisualEvidence:
    episode: int
    action: int
    observation: int
    target: str | None
    camera: str
    verdict: Literal["lifted", "on_support", "unknown"]
    reason: str

    def for_receipt(self, receipt: ActionReceipt):
        if (
            self.episode != receipt.episode
            or self.action != receipt.action
            or self.observation != receipt.observation_after
            or self.target is None
            or self.target != receipt.target
        ):
            return "unknown"
        return self.verdict
