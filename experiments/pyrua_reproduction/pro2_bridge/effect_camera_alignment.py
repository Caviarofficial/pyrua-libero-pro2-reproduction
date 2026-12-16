"""Reproject delivered RGB-D into another capture's calibrated camera frame."""

from dataclasses import dataclass

import cv2
import numpy as np

from .effect_reacquisition import (MAX_CENTER_ERROR_PX, WINDOW_RADII, Reacquisition,
                                   patch_at, unique_match)


@dataclass(frozen=True)
class WarpedFrame:
    gray: np.ndarray
    source_pixels: np.ndarray


def image_rays(packet):
    gray = cv2.cvtColor(packet["rgb"], cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    y, x = np.indices((height, width))
    pixels = np.stack((x, y), axis=-1)
    homogeneous = np.column_stack((pixels.reshape(-1, 2), np.ones(width * height)))
    depth = packet["depth"].reshape(-1)
    valid = (depth >= 0) & (depth < 1)
    distance = packet["near"] / (1 - depth[valid] * (1 - packet["near"] / packet["far"]))
    rays = np.linalg.solve(packet["k"], homogeneous[valid].T).T * distance[:, None]
    return rays, gray.ravel()[valid], pixels.reshape(-1, 2)[valid]


def warp_gray(source, destination):
    """Keep the nearest projected sample at each destination pixel."""
    rays, intensity, pixels = image_rays(source)
    relative = np.linalg.solve(destination["pose"], source["pose"])
    xyz = rays @ relative[:3, :3].T + relative[:3, 3]
    keep = (xyz[:, 2] > 0) & np.isfinite(xyz).all(axis=1)
    xyz, intensity, pixels = xyz[keep], intensity[keep], pixels[keep]
    homogeneous = xyz @ destination["k"].T
    uv = homogeneous[:, :2] / homogeneous[:, 2:]
    height, width = destination["rgb"].shape[:2]
    keep = ((uv >= -1.) & (uv <= (width, height))).all(axis=1)
    uv, depth = uv[keep], xyz[keep, 2]
    intensity, pixels = intensity[keep], pixels[keep]
    # Subpixel splats fill sampling gaps from modest viewpoint changes.
    # A nearer sample wins only within its local footprint. Farther surfaces
    # never overwrite it, and unsupported pixels stay invalid.
    floor = np.floor(uv).astype(np.int32)
    points = (floor[:, None] + [[0, 0], [1, 0], [0, 1], [1, 1]]).reshape(-1, 2)
    distances = np.linalg.norm(points - np.repeat(uv, 4, axis=0), axis=1)
    valid = ((points >= 0) & (points < (width, height))).all(axis=1) & (distances <= .85)
    points = points[valid]
    source_index = np.repeat(np.arange(len(uv)), 4)[valid]
    flat = points[:, 1] * width + points[:, 0]
    order = np.lexsort((distances[valid], depth[source_index], flat))
    _, first = np.unique(flat[order], return_index=True)
    nearest = order[first]
    gray = np.zeros(height * width, dtype=np.uint8)
    ancestry = np.full((height * width, 2), -1, dtype=np.int32)
    gray[flat[nearest]] = intensity[source_index[nearest]]
    ancestry[flat[nearest]] = pixels[source_index[nearest]]
    return WarpedFrame(gray.reshape(height, width), ancestry.reshape(height, width, 2))


def match_aligned(initial, warped, seed):
    """Evaluate only uniquely matched patches with geometry behind the evidence."""
    recovered = []
    for radius in WINDOW_RADII:
        source_patch = patch_at(initial, seed, radius)
        unique, reason = unique_match(initial, source_patch, radius)
        if unique is None:
            return Reacquisition(None, f"initial_{reason}")
        pixel, reason = unique_match(warped.gray, source_patch, radius,
                                     valid_pixels=warped.source_pixels[..., 0] >= 0)
        if pixel is None:
            return Reacquisition(None, f"aligned_{reason}")
        reverse, reason = unique_match(initial, patch_at(warped.gray, pixel, radius), radius)
        if reverse is None:
            return Reacquisition(None, f"aligned_reciprocal_{reason}")
        if np.linalg.norm(reverse - seed) > MAX_CENTER_ERROR_PX:
            return Reacquisition(None, "aligned_reciprocal_seed_mismatch")
        recovered.append(pixel)
    if np.linalg.norm(recovered[1] - recovered[0]) > MAX_CENTER_ERROR_PX:
        return Reacquisition(None, "aligned_scales_disagree")
    x, y = recovered[-1]
    return Reacquisition((int(x), int(y)), "aligned_appearance_agreement")
