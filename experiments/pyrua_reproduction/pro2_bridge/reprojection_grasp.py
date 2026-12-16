"""Compare rigid co-motion and scene-static hypotheses for tracked RGB-D points."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .sensor import camera_frame


@dataclass(frozen=True)
class GraspAnchor:
    source_step: int
    rgb: np.ndarray
    xyz: np.ndarray
    local: np.ndarray
    eef: np.ndarray


def _metric_depth(depth, meta):
    near, far = meta["depth_near"], meta["depth_far"]
    return near / (1 - depth.reshape(depth.shape[:2]) * (1 - near / far))


def grasp_anchor(packet, mask):
    rgb, depth, meta = camera_frame(packet, "agentview", policy=True)
    if mask.shape != rgb.shape[:2]:
        raise ValueError("Target identity mask does not match the delivered raster")
    rows, cols = np.nonzero(mask)
    z = _metric_depth(depth, meta)[rows, cols]
    rays = np.linalg.solve(meta["intrinsic_K"], np.stack([cols, rows, np.ones(len(rows))]))
    camera = meta["extrinsic_cam2world"]
    xyz = (camera[:3, :3] @ (rays * z)).T + camera[:3, 3]
    eef = packet["robot0_eef_pos"]
    rot = Rotation.from_quat(packet["robot0_eef_quat_xyzw"]).as_matrix()
    local = (xyz - eef) @ rot
    near_tip = np.isfinite(local).all(axis=1) & (np.linalg.norm(local, axis=1) <= .065)
    rows, cols, xyz, local = (x[near_tip] for x in (rows, cols, xyz, local))
    if len(xyz) < 25:
        return None
    return GraspAnchor(meta["frame_step"], rgb[rows, cols], xyz, local, eef.copy())


def _visibility_score(world, colors, rgb, metric, meta, *, depth_tol, color_tol):
    camera = meta["extrinsic_cam2world"]
    xyz = (world - camera[:3, 3]) @ camera[:3, :3]
    points = xyz @ meta["intrinsic_K"].T
    front = xyz[:, 2] > 1e-6
    cols_rows = np.zeros((len(world), 2), dtype=int)
    cols_rows[front] = np.rint(points[front, :2] / points[front, 2:]).astype(int)
    cols, rows = cols_rows.T
    valid = front & (cols > 0) & (cols < rgb.shape[1]-1) & (rows > 0) & (rows < rgb.shape[0]-1)
    if np.count_nonzero(valid) < 20:
        return None
    r, c, z = rows[valid], cols[valid], xyz[valid, 2]
    pixels = colors[valid].astype(np.int16)
    matches = np.zeros(len(r), dtype=bool)
    for ry in (-1, 0, 1):
        for cx in (-1, 0, 1):
            color_diff = np.abs(rgb[r+ry, c+cx].astype(np.int16)-pixels).max(axis=1)
            depth_diff = np.abs(metric[r+ry, c+cx] - z)
            matches |= (color_diff <= color_tol) & (depth_diff <= depth_tol)
    return np.count_nonzero(matches) / len(world)


def compare_grasp_projection(anchor, packet, *, depth_tol=.008, color_tol=26):
    rgb, depth, meta = camera_frame(packet, "agentview", policy=True)
    if meta["frame_step"] <= anchor.source_step:
        return None
    eef = packet["robot0_eef_pos"]
    rot = Rotation.from_quat(packet["robot0_eef_quat_xyzw"]).as_matrix()
    prediction = anchor.local @ rot.T + eef
    metric = _metric_depth(depth, meta)
    held = _visibility_score(prediction, anchor.rgb, rgb, metric, meta,
                             depth_tol=depth_tol, color_tol=color_tol)
    static = _visibility_score(anchor.xyz, anchor.rgb, rgb, metric, meta,
                               depth_tol=depth_tol, color_tol=color_tol)
    if held is None or static is None:
        return None
    return dict(held_score=held, static_score=static, eef_dz=float(eef[2]-anchor.eef[2]),
                points=len(anchor.xyz))


def static_surface_reference(packet, mask):
    """Store visible surface rays with colors in world frame for later validation."""
    rgb, depth, meta = camera_frame(packet, "agentview", policy=True)
    if mask.shape != rgb.shape[:2]:
        raise ValueError("Surface mask must match the delivered raster")
    rows, cols = np.nonzero(mask)
    if len(rows) < 100:
        return None
    z = _metric_depth(depth, meta)[rows, cols]
    rays = np.linalg.solve(meta["intrinsic_K"], np.stack([cols, rows, np.ones(len(rows))]))
    camera = meta["extrinsic_cam2world"]
    world = (camera[:3, :3] @ (rays * z)).T + camera[:3, 3]
    keep = np.isfinite(world).all(axis=1) & (z < 3.)
    if np.count_nonzero(keep) < 100:
        return None
    return world[keep], rgb[rows[keep], cols[keep]]


def static_surface_support(reference, packet, *, depth_tol=.008, color_tol=28):
    """Return the fraction of previously visible surface still supported now."""
    rgb, depth, meta = camera_frame(packet, "agentview", policy=True)
    return _visibility_score(*reference, rgb, _metric_depth(depth, meta), meta,
                             depth_tol=depth_tol, color_tol=color_tol)
