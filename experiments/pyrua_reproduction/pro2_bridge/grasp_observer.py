"""Read-only, target-conditioned grasp evidence from delivered RGB-D frames."""

from dataclasses import dataclass

import cv2
import numpy as np

from .sensor import camera_frame


@dataclass(frozen=True)
class GraspEvidence:
    verdict: str
    reason: str
    points: int = 0
    static_error_m: float | None = None
    held_error_m: float | None = None
    target_lift_m: float | None = None


def assess_motion(before, after, before_gripper, after_gripper, *, noise_m, min_lift_m):
    """Compare two motion explanations using matched world points and SE(3) poses."""
    if not np.isfinite([noise_m, min_lift_m]).all() or min(noise_m, min_lift_m) <= 0:
        raise ValueError("Expected positive finite measurement tolerances")
    count = len(before)
    if count < 6:
        return GraspEvidence("uncertain", "too_few_points", count)
    local_before = (before - before_gripper[:3, 3]) @ before_gripper[:3, :3]
    local_after = (after - after_gripper[:3, 3]) @ after_gripper[:3, :3]
    predicted = local_before @ after_gripper[:3, :3].T + after_gripper[:3, 3]
    if np.median(np.linalg.norm(predicted - before, axis=1)) < 3 * noise_m:
        return GraspEvidence("uncertain", "insufficient_gripper_motion", count)
    static = float(np.median(np.linalg.norm(after - before, axis=1)))
    held = float(np.median(np.linalg.norm(local_after - local_before, axis=1)))
    lift = float(np.median(after[:, 2] - before[:, 2]))
    if held <= noise_m and static > 2 * noise_m and lift >= min_lift_m:
        verdict, reason = "held", "target_lift_and_rigid_motion"
    elif static <= noise_m and held > 2 * noise_m and predicted[:, 2].mean() - before[:, 2].mean() >= min_lift_m:
        verdict, reason = "empty", "target_stationary_during_lift"
    else:
        verdict, reason = "uncertain", "motion_not_explained"
    return GraspEvidence(verdict, reason, count, static, held, lift)


def _pixel_points(pixels, depth, meta):
    ij = np.rint(pixels).astype(int)
    value = depth[ij[:, 1], ij[:, 0]].reshape(-1)
    valid = np.isfinite(value) & (value >= 0) & (value < 1)
    near, far = meta["depth_near"], meta["depth_far"]
    z = near / (1 - value * (1 - near / far))
    rays = np.linalg.solve(meta["intrinsic_K"], np.c_[pixels, np.ones(len(pixels))].T).T
    transform = meta["extrinsic_cam2world"]
    return (rays * z[:, None]) @ transform[:3, :3].T + transform[:3, 3], valid


def observe_grasp(before, after, camera, mask_before, mask_after, before_gripper,
                  after_gripper, *, noise_m, min_lift_m, roundtrip_px, policy=False):
    """Use two independently identified masks. Missing identity is an abstention."""
    rgb0, depth0, meta0 = camera_frame(before, camera, policy=policy)
    rgb1, depth1, meta1 = camera_frame(after, camera, policy=policy)
    if meta1["frame_step"] <= meta0["frame_step"]:
        return GraspEvidence("uncertain", "repeated_or_reversed_source_frame")
    if mask_before is None or mask_after is None:
        return GraspEvidence("uncertain", "missing_target_identity")
    if mask_before.shape != rgb0.shape[:2] or mask_after.shape != rgb1.shape[:2]:
        raise ValueError("Target mask must match the corresponding delivered image")
    gray0, gray1 = (cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
                    for rgb in (rgb0, rgb1))
    corners = cv2.goodFeaturesToTrack(gray0, maxCorners=64, qualityLevel=0.02,
                                      minDistance=4, mask=mask_before.astype(np.uint8))
    if corners is None:
        return GraspEvidence("uncertain", "target_has_no_trackable_features")
    next_corners, ok1, _ = cv2.calcOpticalFlowPyrLK(gray0, gray1, corners, None)
    if next_corners is None:
        return GraspEvidence("uncertain", "forward_tracking_failed")
    finite = np.isfinite(next_corners[:, 0]).all(axis=1) & ok1.ravel().astype(bool)
    corners, next_corners = corners[finite], next_corners[finite]
    if not len(corners):
        return GraspEvidence("uncertain", "forward_tracking_failed")
    returned, ok2, _ = cv2.calcOpticalFlowPyrLK(gray1, gray0, next_corners, None)
    if returned is None:
        return GraspEvidence("uncertain", "backward_tracking_failed")
    p0, p1 = corners[:, 0], next_corners[:, 0]
    good = ok2.ravel().astype(bool) & (np.linalg.norm(returned[:, 0] - p0, axis=1) <= roundtrip_px)
    p0, p1 = p0[good], p1[good]
    xy = np.rint(p1).astype(int)
    height, width = gray1.shape
    within = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    p0, p1, xy = p0[within], p1[within], xy[within]
    identity = mask_after[xy[:, 1], xy[:, 0]].astype(bool)
    p0, p1 = p0[identity], p1[identity]
    if len(p0) < 6 or min(np.ptp(p0, axis=0)) < 4:
        return GraspEvidence("uncertain", "insufficient_target_coverage", len(p0))
    w0, valid0 = _pixel_points(p0, depth0, meta0)
    w1, valid1 = _pixel_points(p1, depth1, meta1)
    use = valid0 & valid1
    return assess_motion(w0[use], w1[use], before_gripper, after_gripper,
                         noise_m=noise_m, min_lift_m=min_lift_m)


def assess_tracked_transition(before, after, *, previously_held, noise_m=.008):
    """Screen a short resegmented track for loss during a closed-gripper lift.

    Inputs are visual object centers and proprioception for the same tracked
    identity. A positive drop requires independent earlier holding evidence.
    """
    if not np.isfinite(noise_m) or noise_m <= 0:
        raise ValueError("Expected positive finite measurement noise")
    if after["source_step"] <= before["source_step"]:
        return GraspEvidence("uncertain", "repeated_or_reversed_source_frame")
    keys = ("center_world_m", "center_in_gripper_m", "eef_world_m")
    if not all(key in item for item in (before, after) for key in keys):
        return GraspEvidence("uncertain", "unconfirmed_target_tracking")
    world, local, eef = (np.asarray(after[key]) - np.asarray(before[key]) for key in keys)
    if not np.isfinite([world, local, eef]).all():
        return GraspEvidence("uncertain", "nonfinite_tracking")
    residual = float(np.linalg.norm(local))
    lift = float(world[2])
    if previously_held and eef[2] > 0 and lift < -2 * noise_m and residual > 3 * noise_m:
        return GraspEvidence("lost", "target_fell_while_gripper_ascended",
                             held_error_m=residual, target_lift_m=lift)
    if eef[2] >= noise_m and lift > 0 and residual <= noise_m:
        return GraspEvidence("co_motion", "target_follows_gripper",
                             held_error_m=residual, target_lift_m=lift)
    return GraspEvidence("uncertain", "insufficient_co_motion_or_drop_evidence",
                         held_error_m=residual, target_lift_m=lift)
