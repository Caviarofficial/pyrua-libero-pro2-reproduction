"""Candidate evaluator for an unsent action sequence.

The caller supplies the latest visible state and a policy-level decision.
This module has no simulator audit input and does not override terminal flags.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ActionInterruption:
    step: int
    primitive: str
    reason: str
    submitted_count: int
    discarded_count: int


@dataclass(frozen=True)
class SequenceResult:
    replies: tuple
    interruption: ActionInterruption | None = None


def guarded_sequence(actions, *, primitive, observation, step, send, check):
    """Check each unsent action against the newest observation, then send or stop.

    check returns a reason string only for a candidate decision to interrupt.
    send returns a Gym-style observation, reward, terminated, truncated, info.
    """
    pending = tuple(actions)
    replies = []
    for index, action in enumerate(pending):
        reason = check(observation, action)
        if reason is not None:
            return SequenceResult(tuple(replies), ActionInterruption(
                step + index, primitive, reason, index, len(pending) - index))
        result = send(action)
        replies.append(result)
        observation, _, terminated, truncated, _ = result
        if terminated or truncated:
            break
    return SequenceResult(tuple(replies))


@dataclass
class RetryWindow:
    """Track attempts only while the same visible goal and mode persist."""

    max_no_progress_attempts: int
    goal: str | None = None
    mode: str | None = None
    count: int = 0

    def record(self, goal, mode, *, improvement, remaining_steps, required_steps):
        """Return a scheduler reason for changing tactic, or None to continue."""
        if min(remaining_steps, required_steps) < 0 or self.max_no_progress_attempts < 1:
            raise ValueError("Invalid retry budget")
        if (goal, mode) != (self.goal, self.mode) or improvement:
            self.goal, self.mode, self.count = goal, mode, 0
        if not improvement:
            self.count += 1
        if remaining_steps < required_steps:
            return "insufficient_steps_for_same_attempt"
        if self.count >= self.max_no_progress_attempts:
            return "repeated_attempt_without_progress"
        return None
