"""Geometric release check from visible opening and held-object estimates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReleaseEvidence:
    verdict: str
    reason: str
    margin_m: float | None = None


def assess_release(opening_xy, object_offsets_xy, eef_xy, *, geometry_step,
                   current_source_step, max_source_age, uncertainty_m,
                   descent_error_m, descent_tolerance_m):
    """Check the footprint against an ordered convex opening in world XY.

    Object offsets are footprint vertices relative to the current gripper origin,
    expressed in world axes at the predicted release orientation.
    """
    if geometry_step is None or current_source_step is None:
        return ReleaseEvidence("uncertain", "missing_source_frame")
    age = current_source_step - geometry_step
    if not 0 <= age <= max_source_age:
        return ReleaseEvidence("uncertain", "stale_or_unaligned_geometry")
    if descent_error_m is None or not np.isfinite(descent_error_m):
        return ReleaseEvidence("uncertain", "missing_descent_measurement")
    if not np.isfinite([uncertainty_m, descent_tolerance_m]).all() or min(
            uncertainty_m, descent_error_m, descent_tolerance_m) < 0:
        raise ValueError("Expected finite nonnegative bounds")
    if descent_error_m > descent_tolerance_m:
        return ReleaseEvidence("hold", "descent_not_reached")
    if opening_xy is None or object_offsets_xy is None or eef_xy is None:
        return ReleaseEvidence("uncertain", "missing_release_geometry")
    opening = np.asarray(opening_xy, dtype=float)
    offsets = np.asarray(object_offsets_xy, dtype=float)
    eef = np.asarray(eef_xy, dtype=float)
    if (opening.ndim != 2 or opening.shape[1:] != (2,) or len(opening) < 3
            or offsets.ndim != 2 or offsets.shape[1:] != (2,) or len(offsets) < 3
            or eef.shape != (2,) or not np.isfinite(opening).all()
            or not np.isfinite(offsets).all() or not np.isfinite(eef).all()):
        return ReleaseEvidence("uncertain", "invalid_release_geometry")
    edges = np.roll(opening, -1, axis=0) - opening
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths < 1e-8):
        return ReleaseEvidence("uncertain", "degenerate_opening_edges")
    normals = np.c_[-edges[:, 1], edges[:, 0]] / lengths[:, None]
    # Convex ordered vertices must lie on the inner side of every edge.
    offsets_from_edges = opening[None, :, :] - opening[:, None, :]
    side = np.einsum("evk,ek->ev", offsets_from_edges, normals)
    if np.max(side) <= 1e-8:
        normals *= -1
        side *= -1
    if np.min(side) < -1e-8 or np.max(side) < 1e-8:
        return ReleaseEvidence("uncertain", "nonconvex_or_degenerate_opening")
    footprint = offsets + eef
    distance = np.einsum("evk,ek->ev", footprint[None, :, :] - opening[:, None, :], normals)
    margin = float(distance.min()) - uncertainty_m
    if margin <= 0:
        return ReleaseEvidence("hold", "footprint_overlaps_opening_boundary", margin)
    return ReleaseEvidence("aligned", "footprint_inside_opening", margin)


@dataclass(frozen=True)
class PlacementTarget:
    """A scoped set of geometric commands derived from a visible opening."""

    opening_xy: np.ndarray
    object_offsets_xy: np.ndarray
    release_xyz: tuple[float, float, float]
    approach_height_m: float

    @classmethod
    def from_geometry(cls, opening_xy, object_offsets_xy, rim_height_m, object_low_offset_m,
                      eef_height_m, *, release_clearance_m=.022, lift_clearance_m=.075):
        opening = np.asarray(opening_xy, dtype=float)
        footprint = np.asarray(object_offsets_xy, dtype=float)
        if (opening.ndim != 2 or opening.shape[1:] != (2,) or len(opening) < 3
                or footprint.ndim != 2 or footprint.shape[1:] != (2,) or len(footprint) < 3
                or not np.isfinite(opening).all() or not np.isfinite(footprint).all()):
            raise ValueError("Expected finite planar rim and footprint polygons")
        heights = [rim_height_m, object_low_offset_m, eef_height_m,
                   release_clearance_m, lift_clearance_m]
        if not np.isfinite(heights).all() or min(release_clearance_m, lift_clearance_m) < 0:
            raise ValueError("Invalid release height estimates")
        xy = opening.mean(axis=0) - footprint.mean(axis=0)
        release_z = float(rim_height_m + release_clearance_m - object_low_offset_m)
        return cls(opening.copy(), footprint.copy(), (float(xy[0]), float(xy[1]), release_z),
                   float(max(eef_height_m, release_z) + lift_clearance_m))

    def waypoints(self, current_eef_xy):
        x, y, z = self.release_xyz
        return ((float(current_eef_xy[0]), float(current_eef_xy[1]), self.approach_height_m),
                (x, y, self.approach_height_m), (x, y, z))

    def check(self, eef_xyz, *, geometry_step, current_source_step, max_source_age,
              uncertainty_m, descent_tolerance_m):
        return assess_release(self.opening_xy, self.object_offsets_xy, eef_xyz[:2],
            geometry_step=geometry_step, current_source_step=current_source_step,
            max_source_age=max_source_age, uncertainty_m=uncertainty_m,
            descent_error_m=abs(float(eef_xyz[2]) - self.release_xyz[2]),
            descent_tolerance_m=descent_tolerance_m)


@dataclass(frozen=True)
class ReleaseRecovery:
    next_phase: str
    reason: str
    geometry_step: int | None
    proposed_eef_xyz: tuple[float, float, float] | None = None
    current_margin_m: float | None = None
    proposed_margin_m: float | None = None


def release_recovery(target, eef_xyz, *, holding_confirmed, geometry_step,
                     current_source_step, max_source_age, uncertainty_m, descent_tolerance_m):
    """Propose a release-stage correction using only the verified visible geometry."""
    if not holding_confirmed:
        return ReleaseRecovery("verify_holding", "holding_not_verified", geometry_step)
    if target is None:
        return ReleaseRecovery("refresh_opening", "missing_release_geometry", geometry_step)
    eef_xyz = np.asarray(eef_xyz, dtype=float)
    if eef_xyz.shape != (3,) or not np.isfinite(eef_xyz).all():
        return ReleaseRecovery("refresh_opening", "invalid_current_eef_pose", geometry_step)
    requirements = dict(geometry_step=geometry_step, current_source_step=current_source_step,
                        max_source_age=max_source_age, uncertainty_m=uncertainty_m,
                        descent_tolerance_m=descent_tolerance_m)
    observed = target.check(eef_xyz, **requirements)
    if observed.verdict == "uncertain":
        return ReleaseRecovery("refresh_opening", observed.reason, geometry_step)
    if observed.verdict == "aligned":
        return ReleaseRecovery("release", observed.reason, geometry_step,
                               current_margin_m=observed.margin_m)
    proposed = target.check(target.release_xyz, **requirements)
    if proposed.verdict != "aligned":
        return ReleaseRecovery("refresh_opening", "no_release_pose_with_verified_margin", geometry_step,
                               current_margin_m=observed.margin_m, proposed_margin_m=proposed.margin_m)
    lower_pose = (float(eef_xyz[0]), float(eef_xyz[1]), target.release_xyz[2])
    lower = target.check(lower_pose, **requirements)
    if lower.verdict == "aligned":
        return ReleaseRecovery("lower", observed.reason, geometry_step, lower_pose,
                               observed.margin_m, lower.margin_m)
    return ReleaseRecovery("realign", lower.reason, geometry_step, target.release_xyz,
                           lower.margin_m, proposed.margin_m)
