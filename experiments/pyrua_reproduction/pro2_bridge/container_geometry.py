"""Measure a visible basket rim from a fresh RGB-D mask."""

import cv2
import numpy as np

from .sensor import camera_frame


def mask_cloud(observation, camera, mask, *, policy=False):
    """Back-project every valid masked pixel using its delivered calibration."""
    rgb, depth, meta = camera_frame(observation, camera, policy=policy)
    if mask.shape != rgb.shape[:2]:
        raise ValueError("Mask must align with the RGB raster")
    row, col = np.nonzero(mask)
    normalized = depth[row, col].reshape(-1)
    valid = np.isfinite(normalized) & (normalized >= 0) & (normalized < 1)
    near, far = meta["depth_near"], meta["depth_far"]
    z = near / (1 - normalized[valid] * (1 - near / far))
    pixels = np.stack([col[valid], row[valid], np.ones(len(z))])
    ray = np.linalg.solve(meta["intrinsic_K"], pixels)
    transform = meta["extrinsic_cam2world"]
    return (transform[:3, :3] @ (ray * z)).T + transform[:3, 3]


def basket_rim(observation, camera, mask, *, policy=False, vertical_band_m=.018):
    """Estimate a planar rim envelope; return unknown if only a narrow edge is visible."""
    cloud = mask_cloud(observation, camera, mask, policy=policy)
    if len(cloud) < 100:
        return {"reason": "insufficient_depth"}
    # Drop invalid edge pixels and the extrema before identifying the raised rim.
    z = cloud[:, 2]
    top = float(np.quantile(z, .95))
    band = cloud[(z >= top - vertical_band_m) & (z <= np.quantile(z, .995))]
    if len(band) < 80:
        return {"reason": "insufficient_rim_samples"}
    q_low, q_high = np.quantile(band[:, :2], [.02, .98], axis=0)
    band = band[np.all((band[:, :2] >= q_low) & (band[:, :2] <= q_high), axis=1)]
    if len(band) < 60:
        return {"reason": "insufficient_rim_after_trimming"}
    hull = cv2.convexHull(np.ascontiguousarray(band[:, :2], dtype=np.float32))
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    sides = np.linalg.norm(box - np.roll(box, 1, axis=0), axis=1)
    if sides.min() < .035 or cv2.contourArea(hull) < .004:
        return {"reason": "rim_width_or_area_unresolved"}
    lo, hi = np.quantile(cloud[:, :2], [.05, .95], axis=0)
    # A visible rim band can consist mostly of the front wall. Report the two
    # independent center estimates so the caller can account for the ambiguity.
    return {"center_xy": ((lo + hi) / 2).tolist(),
            "rim_center_xy": box.mean(axis=0).tolist(), "rim_z": top,
            "visible_rim_hull_xy": hull.reshape(-1, 2).tolist(),
            "rim_widths_m": sides[:2].tolist(), "points": len(band)}


def estimate_basket_translation(before_cloud, after_cloud, initial_xy):
    """Estimate translation in XY from visible 3D surfaces, tolerating occlusion.

    Both point clouds are in world coordinates. This model is only appropriate
    when orientation is assumed fixed. The residual summarizes overlap rather
    than certifying that the candidate opening can accept the held object.
    """
    from scipy.spatial import cKDTree

    def sampled(cloud):
        # Uniform spatial sampling prevents a nearby, densely rasterized wall
        # from dominating the score.
        vox = np.floor(cloud / .006).astype(np.int64)
        _, keep = np.unique(vox, axis=0, return_index=True)
        return cloud[keep]

    a, b = sampled(before_cloud), sampled(after_cloud)
    if len(a) < 100 or len(b) < 100:
        return None
    tree_a, tree_b = cKDTree(a), cKDTree(b)

    def score(xy):
        shift = np.r_[xy, 0.]
        distances_a = tree_b.query(a + shift)[0]
        distances_b = tree_a.query(b - shift)[0]
        return float(max(np.quantile(distances_a, .65), np.quantile(distances_b, .65)))

    origin = np.asarray(initial_xy, dtype=float)
    for radius, increment in ((.06, .012), (.012, .002)):
        candidates = [origin + [x, y] for x in np.arange(-radius, radius + 1e-7, increment)
                      for y in np.arange(-radius, radius + 1e-7, increment)]
        winner = min(candidates, key=lambda xy: (score(xy), float(np.linalg.norm(xy - origin))))
        residual, origin = score(winner), winner
    return {"translation_xy_m": origin.tolist(), "overlap_residual_m": residual,
            "sample_points": [len(a), len(b)]}


def horizontal_rim_from_pixels(observation, camera, vertices_rc, *, policy=False):
    """Back-project visually identified rim vertices onto their robust horizontal plane."""
    _, depth, meta = camera_frame(observation, camera, policy=policy)
    vertices = np.asarray(vertices_rc, dtype=float)
    if (vertices.shape != (4, 2) or not np.isfinite(vertices).all()
            or np.any(vertices < 0) or np.any(vertices >= np.asarray(depth.shape[:2]) - 1)):
        raise ValueError("Four in-bounds rim pixels required")
    ij = np.rint(vertices).astype(int)
    near, far = meta["depth_near"], meta["depth_far"]
    val = depth[ij[:, 0], ij[:, 1]].reshape(-1)
    if not np.all(np.isfinite(val) & (val >= 0) & (val < 1)):
        raise ValueError("Nonfinite rim depth")
    rz = near / (1 - val * (1 - near / far))
    rays = np.linalg.solve(meta["intrinsic_K"],
                           np.c_[vertices[:, ::-1], np.ones(4)].T)
    transform = meta["extrinsic_cam2world"]
    rays = (transform[:3, :3] @ rays).T
    camera_xyz = transform[:3, 3]
    measured = rays * rz[:, None] + camera_xyz
    z = float(np.median(measured[:, 2]))
    if np.ptp(measured[:, 2]) > .035 or np.any(np.abs(rays[:, 2]) < .01):
        raise ValueError("Visible rim corners do not support one horizontal plane")
    intersection = rays * ((z - camera_xyz[2]) / rays[:, 2])[:, None] + camera_xyz
    return intersection[:, :2], z


def register_basket_xy_yaw(before_cloud, after_cloud, pivot, initial_xy):
    """Register a visible rim's horizontal position and heading from full masks."""
    from scipy.spatial import cKDTree

    def sampled(cloud):
        _, idx = np.unique(np.floor(cloud / .007).astype(np.int64), axis=0, return_index=True)
        return cloud[idx]

    before, after = sampled(before_cloud), sampled(after_cloud)
    if min(len(before), len(after)) < 100:
        return None
    pivot = np.r_[pivot, 0.]
    local = before - pivot
    tree_local, tree_after = cKDTree(local), cKDTree(after)

    def score(params):
        tx, ty, yaw = params
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        origin = pivot + [tx, ty, 0.]
        forward = tree_after.query(local @ rotation.T + origin)[0]
        reverse = tree_local.query((after - origin) @ rotation)[0]
        return float(max(np.quantile(forward, .60), np.quantile(reverse, .60)))

    tx, ty = np.asarray(initial_xy, dtype=float)
    origin = np.array([tx, ty, 0.])
    for xy_span, xy_step, yaw_span, yaw_step in (
            (.048, .016, 30, 10), (.016, .008, 10, 5), (.008, .004, 5, 2.5)):
        xy = np.arange(-xy_span, xy_span + 1e-8, xy_step)
        yaw = np.deg2rad(np.arange(-yaw_span, yaw_span + 1e-8, yaw_step))
        options = [origin + [x, y, angle] for x in xy for y in xy for angle in yaw]
        origin = min(options, key=score)
    return {"pivot_xy_m": pivot[:2].tolist(), "translation_xy_m": origin[:2].tolist(),
            "yaw_rad": float(origin[2]), "overlap_residual_m": score(origin)}


def move_opening(opening_xy, transform):
    pivot = np.asarray(transform["pivot_xy_m"])
    yaw = transform["yaw_rad"]
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    return (np.asarray(opening_xy) - pivot) @ rotation.T + pivot + transform["translation_xy_m"]


def infer_rectangular_opening(observation, mask, *, minimum_width_m=.095,
                              shrink_m=.013, policy=True):
    """Estimate an inset rim from visible RGB-D when four sides have support."""
    cloud = mask_cloud(observation, "agentview", mask, policy=policy)
    if len(cloud) < 250:
        return None
    z = cloud[:, 2]
    top = float(np.quantile(z, .995))
    fits = []
    for height in np.arange(top - .045, top + .001, .004):
        band = cloud[np.abs(z - height) <= .009, :2]
        if len(band) < 75:
            continue
        lo, hi = np.quantile(band, [.015, .985], axis=0)
        band = band[np.all((band >= lo) & (band <= hi), axis=1)]
        if len(band) < 65:
            continue
        (cx, cy), (width, length), degrees = cv2.minAreaRect(band.astype(np.float32))
        if min(width, length) < minimum_width_m or max(width, length) > .25:
            continue
        center = np.array([cx, cy])
        angle = np.deg2rad(degrees)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        local = (band - center) @ rotation
        half = np.array([width, length]) / 2
        supports = []
        for axis in (0, 1):
            other = 1 - axis
            for sign in (-1, 1):
                near_edge = (np.abs(local[:, axis] - sign * half[axis]) <= .012)
                along = local[near_edge, other]
                counts = np.histogram(along, bins=np.linspace(-half[other], half[other], 5))[0]
                supports.append(int(np.count_nonzero(counts >= 2)))
        if min(supports) < 2:
            continue
        inner = half - shrink_m
        if np.any(inner <= 0):
            continue
        x, y = inner
        contour = np.array([[-x, -y], [x, -y], [x, y], [-x, y]]) @ rotation.T + center
        fits.append(dict(height=float(height), contour=contour.tolist(), side_support=supports,
                         center_xy=center.tolist()))
    return max(fits, key=lambda fit: (min(fit["side_support"]), sum(fit["side_support"]),
                                     fit["height"])) if fits else None
