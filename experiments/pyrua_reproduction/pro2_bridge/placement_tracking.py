"""Track changes to a candidate placement reference using rendered RGB-D."""

from dataclasses import dataclass

import cv2
import numpy as np

from .container_geometry import basket_rim
from .sensor import camera_frame


@dataclass(frozen=True)
class BasketObservation:
    step: int
    source_step: int
    center_xy: tuple[float, float]
    rgb: np.ndarray
    mask: np.ndarray
    score: float | None


def estimate_basket(observation, step, segment):
    """Segment only the delivered fixed camera, with the caller's SAM service."""
    rgb, _, meta = camera_frame(observation, "agentview", policy=True)
    if meta["frame_step"] != max(0, step - 1):
        return None
    result = segment(rgb, text_prompt="woven basket", min_score=.2)
    if not result.found:
        return None
    geometry = basket_rim(observation, "agentview", result.mask, policy=True)
    if "center_xy" not in geometry:
        return None
    return BasketObservation(step, meta["frame_step"], tuple(geometry["center_xy"]),
                             rgb.copy(), result.mask.astype(bool), result.score)


def visible_change(observation, reference):
    """Inexpensive screen for whether the old mask needs fresh segmentation."""
    rgb, _, meta = camera_frame(observation, "agentview", policy=True)
    if meta["frame_step"] <= reference.source_step:
        return None
    interior = cv2.erode(reference.mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if np.count_nonzero(interior) < 80 or rgb.shape != reference.rgb.shape:
        return None
    delta = np.abs(rgb.astype(np.int16) - reference.rgb.astype(np.int16))
    return float(np.mean(delta[interior].max(axis=1) > 18))


def displacement_m(reference, current):
    return float(np.linalg.norm(np.subtract(current.center_xy, reference.center_xy)))


class VerifiedOpeningReference:
    """Track an already verified basket opening through the remaining jaw actions."""

    def __init__(self, surface, record):
        self.surface = surface
        self.record = record

    def __call__(self, observation, revision, step):
        from .action_barrier import GoalCheck
        from .reprojection_grasp import static_surface_support

        source = int(observation["agentview_policy_calibration_depth"][27])
        if source != max(0, step - 1):
            return GoalCheck(revision, False, "basket camera has no current source frame", step)
        support = static_surface_support(self.surface, observation)
        valid = support is not None and support >= .45
        self.record(dict(event="candidate_opening_reference_support", step=step,
                         goal_revision=revision, support=support))
        return GoalCheck(revision, valid,
                         "live opening surface verified" if valid
                         else "changed basket region could not be localized", step)


class BasketReferenceVerifier:
    """Evaluate a previously measured basket reference at the current step.

    Center movement can invalidate a goal. A stationary center alone does not
    authorize a release; an optional footprint check supplies that evidence.
    """

    def __init__(self, reference, segment, record, *, change_fraction=.25,
                 displacement_threshold_m=.06, footprint_check=None):
        self.reference = reference
        self.segment = segment
        self.record = record
        self.change_fraction = change_fraction
        self.displacement_threshold_m = displacement_threshold_m
        self.footprint_check = footprint_check

    def __call__(self, observation, revision, step):
        from .action_barrier import GoalCheck

        source = int(observation["agentview_policy_calibration_depth"][27])
        if source != max(0, step - 1):
            return GoalCheck(revision, False, "basket camera has no current source frame", step)
        fraction = visible_change(observation, self.reference)
        if fraction is None and step != self.reference.step:
            return GoalCheck(revision, False, "basket region not observed on a newer frame", step)
        if fraction is not None and fraction >= self.change_fraction:
            current = estimate_basket(observation, step, self.segment)
            row = {"event": "candidate_basket_resegmented", "step": step, "source_step": source,
                   "goal_revision": revision, "changed_fraction": fraction}
            if current is None:
                self.record({**row, "reason": "no reliable basket geometry"})
                return GoalCheck(revision, False, "changed basket region could not be localized", step)
            displacement = displacement_m(self.reference, current)
            self.record({**row, "displacement_m": displacement, "basket_xy": current.center_xy})
            if displacement > self.displacement_threshold_m:
                return GoalCheck(revision, False, "visible basket moved", step)
        if self.footprint_check is not None:
            evidence = self.footprint_check(observation, step)
            return GoalCheck(revision, evidence.verdict == "aligned", evidence.reason, step)
        return GoalCheck(revision, True, "no stale basket reference evidence", step)
