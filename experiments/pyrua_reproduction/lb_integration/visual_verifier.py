"""Conservative comparison of identified object surfaces before and after a lift.

Inputs must come from public segmentation and camera depth at the bound action.
A surface anchor is required because an unchanged object may already be held.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ObjectObservation:
    target: str
    camera: str
    revision: int
    median_xyz: tuple[float, float, float]
    score: float
    ambiguous: bool = False
    identity_verified: bool = False


def verify_lift(before, after, *, target, revision_before, revision_after,
                eef_lift_m, source_surface_z):
    if before is None or after is None or source_surface_z is None:
        return "unknown", "missing object observation or support reference"
    if (
        before.target != target or after.target != target
        or before.camera != after.camera
        or before.revision != revision_before or after.revision != revision_after
        or revision_after <= revision_before
        or before.ambiguous or after.ambiguous
        or not before.identity_verified or not after.identity_verified
        or min(before.score, after.score) < .8
    ):
        return "unknown", "identity, observation freshness or mask confidence unresolved"
    numbers=(*before.median_xyz,*after.median_xyz,eef_lift_m,source_surface_z)
    if not all(math.isfinite(v) for v in numbers):
        return "unknown", "nonfinite geometry"
    initial_gap=abs(before.median_xyz[2]-source_surface_z)
    final_gap=abs(after.median_xyz[2]-source_surface_z)
    displacement=math.dist(before.median_xyz,after.median_xyz)
    if initial_gap <= .01 and final_gap <= .01 and displacement <= .01 and eef_lift_m >= .05:
        return "on_support", "identified surface stayed at source while hand lifted"
    # A raised surface alone does not prove the object is retained by the fingers.
    return "unknown", "retained grasp or source-support relation not established"
