"""A candidate-only interlock at the submitted Libero action boundary."""

from dataclasses import dataclass
from typing import Callable


class CandidateActionBlocked(RuntimeError):
    """An unsent action was withheld; the episode remains live."""


@dataclass(frozen=True)
class GoalCheck:
    goal_revision: int
    valid: bool
    reason: str
    observed_step: int


class ActionBarrier:
    """Keep a placement block across tool calls until a newer goal is verified.

    The verifier sees the latest delivered observation only. Its implementation
    decides whether a tracked placement target is still valid. The barrier stays
    disarmed until the caller has explicitly attached a placement operation.
    """

    def __init__(self, verify: Callable, record: Callable):
        self.verify = verify
        self.record = record
        self.armed_revision = None
        self.blocked = None
        self.last_check = None
        self.primitive = None

    def arm(self, revision):
        if self.armed_revision is not None:
            raise ValueError("An active placement requires verification before replacement")
        self.armed_revision = revision

    def replace_goal(self, evidence, step):
        if self.armed_revision is None or evidence.goal_revision <= self.armed_revision:
            return False
        if not evidence.valid or evidence.observed_step != step:
            return False
        self.armed_revision = evidence.goal_revision
        self.blocked = self.last_check = None
        self.record({"event": "candidate_replanned", "step": step,
                     "goal_revision": self.armed_revision, "reason": evidence.reason})
        return True

    def check(self, observation, action, step):
        if self.armed_revision is None or action[6] >= 0:
            return
        # Positioning while unarmed and holding/retracting actions remain available.
        if self.blocked is None:
            if self.last_check is None or self.last_check.observed_step != step:
                self.last_check = self.verify(observation, self.armed_revision, step)
            current = self.last_check
            if current.goal_revision != self.armed_revision or current.observed_step != step:
                self.blocked = "verification does not match the active goal and observation"
            elif not current.valid:
                self.blocked = current.reason
        if self.blocked is not None:
            self.record({"event": "candidate_withheld_action", "step": step,
                         "primitive": self.primitive, "goal_revision": self.armed_revision,
                         "gripper_request": float(action[6]), "reason": self.blocked})
            raise CandidateActionBlocked(
                f"Placement action withheld: {self.blocked}. "
                "Refresh the container and verify the revised placement goal before opening.")
