"""Model-free D02 development probe using visible basket texture and depth."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .sensor import back_project, camera_frame


def locate(template, rgb, center, max_offset_px=None):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    y0 = x0 = 0
    if max_offset_px is not None:
        cy, cx = center
        ypad = max_offset_px + template.shape[0]
        xpad = max_offset_px + template.shape[1]
        y0, x0 = max(0, cy - ypad), max(0, cx - xpad)
        image = image[y0:cy + ypad, x0:cx + xpad]
    best = (-1.0, 0, 0)
    for scale in (.8, .9, 1., 1.1):
        patch = cv2.resize(template, None, fx=scale, fy=scale)
        scores = cv2.matchTemplate(image, patch, cv2.TM_CCOEFF_NORMED)
        py, px = y0 + patch.shape[0] // 2, x0 + patch.shape[1] // 2
        if max_offset_px is not None:
            ry, rx = np.ogrid[py:py + scores.shape[0], px:px + scores.shape[1]]
            scores[(ry - center[0])**2 + (rx - center[1])**2 > max_offset_px**2] = -1.
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score > best[0]:
            best = (score, y + py, x + px)
    return best


def measure(before, after, center, max_offset_px=None):
    camera = "agentview"
    with np.load(before, allow_pickle=False) as first, np.load(after, allow_pickle=False) as second:
        rgb0, _, m0 = camera_frame(first, camera, policy=True)
        rgb1, _, m1 = camera_frame(second, camera, policy=True)
        if m1["frame_step"] <= m0["frame_step"]:
            return {"verdict": "uncertain", "reason": "no_new_source_frame"}
        row, col = center
        template = cv2.cvtColor(rgb0[row-11:row+11, col-20:col+20], cv2.COLOR_RGB2GRAY)
        score, y, x = locate(template, rgb1, center, max_offset_px)
        # A small patch median is less sensitive to single depth-edge pixels.
        def world(packet, r, c):
            return np.median([back_project(packet, camera, r + dy, c + dx, policy=True)
                              for dy in (-2, 0, 2) for dx in (-2, 0, 2)], axis=0)
        delta = world(second, y, x) - world(first, row, col)
        distance = float(np.linalg.norm(delta[:2]))
        return dict(score=score, center_rc=[y, x], delta_m=delta.tolist(),
                    xy_displacement_m=distance, source_steps=[m0["frame_step"], m1["frame_step"]],
                    verdict="uncertain" if score < .5 else ("moved" if distance >= .06 else "stable"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    results = []
    # Center of the basket's woven front panel in each pre-trigger RGB image.
    seeds = {"t1-s142-D02": (145, 206), "t1-s143-D02": (148, 206),
             "t8-s142-D02": (149, 205), "t8-s143-D02": (147, 205)}
    for key, center in seeds.items():
        for case in ("BASE", "D02"):
            captures = sorted((args.evidence / key).glob(f"{case}-*.npz"))
            results.append(dict(block=key, case=case, annotation_rc=center,
                                global_search=[measure(captures[0], f, center) for f in captures[1:]],
                                local_search=[measure(captures[0], f, center, 50) for f in captures[1:]]))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
