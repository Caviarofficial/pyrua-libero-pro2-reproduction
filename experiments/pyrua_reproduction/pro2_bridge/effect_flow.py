"""Carry a manually bound landmark through consecutive RGB observations."""

from typing import Iterable

import cv2
import numpy as np


def track_chain(frames: Iterable[np.ndarray], seed, *, maximum_roundtrip_px=0.8):
    """Track locally without re-acquiring after occlusion or switching identity.

    The caller must supply aligned grayscale frames in source capture order.
    Surviving points are evidence candidates, not an identity guarantee.
    """
    return track_correspondences(
        frames, seed, maximum_roundtrip_px=maximum_roundtrip_px
    )[1]


def track_correspondences(frames, seed, *, maximum_roundtrip_px=0.8):
    """Return the initial and final pixels of only the surviving tracks."""
    empty = np.empty((0, 2), dtype=np.float32)
    final = (empty, empty)
    for final in track_history(frames, seed, maximum_roundtrip_px=maximum_roundtrip_px):
        pass
    return final


def track_history(frames, seed, *, maximum_roundtrip_px=0.8):
    """Yield the surviving tracks for each frame without reprocessing prefixes."""
    if not np.isfinite(maximum_roundtrip_px) or maximum_roundtrip_px <= 0:
        raise ValueError("Expected a positive finite round-trip bound")
    iterator = iter(frames)
    previous = next(iterator, None)
    if previous is None:
        return
    x, y = seed
    points = np.array(
        [[[x + dx, y + dy]] for dx in (-2, 0, 2) for dy in (-2, 0, 2)], dtype=np.float32
    )
    height, width = previous.shape
    inside = ((points[:, 0] >= 0) & (points[:, 0] < (width, height))).all(axis=1)
    initial = points = points[inside]
    yield initial[:, 0], points[:, 0]
    for current in iterator:
        if current.shape != previous.shape:
            initial, points = initial[:0], points[:0]
        if len(points):
            initial, points = advance(
                previous, current, initial, points, maximum_roundtrip_px
            )
        yield initial[:, 0], points[:, 0]
        previous = current


def advance(previous, current, initial, points, roundtrip_bound):
    forward, status, _ = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None, winSize=(11, 11), maxLevel=2
    )
    if forward is None or status is None:
        return initial[:0], points[:0]
    height, width = current.shape
    inside = ((forward[:, 0] >= 0) & (forward[:, 0] < (width, height))).all(axis=1)
    valid = status.ravel().astype(bool) & inside
    initial, points, forward = initial[valid], points[valid], forward[valid]
    if not len(points):
        return initial, forward
    reverse, status, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, forward, None, winSize=(11, 11), maxLevel=2
    )
    if reverse is None or status is None:
        return initial[:0], points[:0]
    roundtrip = np.linalg.norm(reverse[:, 0] - points[:, 0], axis=1)
    valid = status.ravel().astype(bool) & (roundtrip <= roundtrip_bound)
    return initial[valid], forward[valid]
