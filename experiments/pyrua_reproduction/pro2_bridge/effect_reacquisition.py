"""Read-only appearance check for landmarks lost by continuous optical flow."""

from dataclasses import dataclass

import cv2
import numpy as np


WINDOW_RADII = (6, 9)
MIN_SCORE = .86
MIN_MARGIN = .08
MIN_TEXTURE_STD = 6.
MAX_CENTER_ERROR_PX = 1.5
CONFIRM_FRAMES = 3
OFFSETS = np.array([(x, y) for x in (-2, 0, 2) for y in (-2, 0, 2)])


@dataclass(frozen=True)
class Reacquisition:
    pixel: tuple[int, int] | None
    reason: str


def patch_at(image, point, radius):
    x, y = point
    if not (radius <= x < image.shape[1] - radius and radius <= y < image.shape[0] - radius):
        return None
    return image[y - radius:y + radius + 1, x - radius:x + radius + 1]


def unique_match(image, patch, radius, *, valid_pixels=None):
    """Find a unique peak outside the immediate neighborhood of the first peak."""
    if patch is None or patch.std() < MIN_TEXTURE_STD:
        return None, "missing_distinctive_texture"
    scores = cv2.matchTemplate(image, patch, cv2.TM_CCOEFF_NORMED)
    if valid_pixels is not None:
        mask = valid_pixels.astype(np.float32)
        height, width = patch.shape
        integral = cv2.integral(mask)
        coverage = (integral[height:, width:] + integral[:-height, :-width]
                    - integral[height:, :-width] - integral[:-height, width:])
        scores[coverage < .9 * patch.size] = -1.
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < MIN_SCORE:
        return None, "appearance_below_threshold"
    exclusion = 2 * radius
    scores[max(0, y - exclusion):y + exclusion + 1,
           max(0, x - exclusion):x + exclusion + 1] = -1.
    if peak - scores.max() < MIN_MARGIN:
        return None, "ambiguous_appearance"
    return np.array([x + radius, y + radius]), "unique_peak"


def reacquire(frames, seed):
    """Check reciprocal appearance on multiple scales and consecutive end frames.

    A match after a gap is appearance-only evidence. Identical replacements can
    remain observationally equivalent, so this check is for shadow scoring.
    """
    if len(frames) <= CONFIRM_FRAMES:
        return Reacquisition(None, "insufficient_confirmation_frames")
    initial = frames[0]
    end = frames[-CONFIRM_FRAMES:]
    if any(frame.shape != initial.shape for frame in end):
        return Reacquisition(None, "capture_resolution_changed")
    last = None
    for radius in WINDOW_RADII:
        patch = patch_at(initial, seed, radius)
        unique, reason = unique_match(initial, patch, radius)
        if unique is None:
            return Reacquisition(None, f"initial_{reason}")
        if np.linalg.norm(unique - seed) > MAX_CENTER_ERROR_PX:
            return Reacquisition(None, "initial_template_off_seed")
        for frame in end:
            pixel, reason = unique_match(frame, patch, radius)
            if pixel is None:
                return Reacquisition(None, reason)
            reverse, reason = unique_match(initial, patch_at(frame, pixel, radius), radius)
            if reverse is None:
                return Reacquisition(None, f"reciprocal_{reason}")
            if np.linalg.norm(reverse - seed) > MAX_CENTER_ERROR_PX:
                return Reacquisition(None, "reciprocal_seed_mismatch")
            if last is not None and np.linalg.norm(pixel - last) > MAX_CENTER_ERROR_PX:
                return Reacquisition(None, "confirmation_positions_disagree")
            last = pixel
    return Reacquisition(tuple(int(v) for v in last), "reciprocal_appearance_agreement")


def patch_tracks(seed, end):
    """Propagate only the 2px neighborhood around the confirmed center."""
    return np.asarray(seed) + OFFSETS, np.asarray(end) + OFFSETS
