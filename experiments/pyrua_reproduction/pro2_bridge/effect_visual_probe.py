"""Model-free RGB-D counterexamples for bound relative effects.

Fixtures render explicit colored landmarks. The evaluator receives pixels,
depth and camera calibration; it does not receive the planted trajectories.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .effect_receipt import ObservedEvent, RelativeSample, ordered_effect, translation_effect


@dataclass(frozen=True)
class Frame:
    tick: int
    rgb: np.ndarray
    depth: np.ndarray
    camera_to_world: np.ndarray


def landmark(frame, channel):
    rgb = frame.rgb.astype(int)
    signal = rgb[..., channel] - np.max(np.delete(rgb, channel, axis=2), axis=2)
    rows, cols = np.where((signal > 40) & np.isfinite(frame.depth))
    if len(rows) != 9 or np.ptp(rows) != 2 or np.ptp(cols) != 2:
        return None
    z = float(np.median(frame.depth[rows, cols]))
    return z * np.array([(cols.mean() - 64) / 180, (rows.mean() - 48) / 180, 1.])


def sample(frame):
    target, reference = landmark(frame, 0), landmark(frame, 1)
    if target is None or reference is None:
        return None
    xyz = tuple(frame.camera_to_world @ (target - reference))
    return RelativeSample("target", "fixture", "capture_tick", frame.tick, xyz, .01)


def evaluate(frames):
    points = [sample(frame) for frame in frames]
    start = points[0]
    events = []
    complete = start is not None
    active = False
    for index, point in enumerate(points[1:], 1):
        if point is None or index != frames[index].tick:
            complete = False
        movement = translation_effect(start, point, minimum_m=.05, expected_change=True)
        if movement.verdict == "unknown":
            complete = False
        elif movement.verdict == "contradicted":
            active = False
        elif not active:
            events.append(ObservedEvent("target", point.stamp))
            active = True
    event = ordered_effect(("target",), events, window=(0, 4), complete=complete, exact=False)
    terminal = translation_effect(start, points[-1], minimum_m=.05, expected_change=True)
    return {"event": event.verdict, "terminal_change": terminal.verdict,
            "event_ticks": [e.stamp for e in events], "complete": complete}


def render(tick, target_offset, neighbor_offset, *, shift, yaw, illumination, occluded):
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    rgb = np.full((96, 128, 3), 24, dtype=np.uint8)
    depth = np.full((96, 128), np.nan)
    locations = [(target_offset, -.08, 1.4), (-.14, .07, 1.4), (.14 + neighbor_offset, .06, 1.4)]
    for channel, xyz in enumerate(locations):
        if channel == 0 and occluded:
            continue
        x, y, z = rotation.T @ (np.asarray(xyz) - shift)
        col, row = int(round(64 + 180*x/z)), int(round(48 + 180*y/z))
        rgb[row-1:row+2, col-1:col+2, channel] = int(190*illumination)
        depth[row-1:row+2, col-1:col+2] = z
    return Frame(tick, rgb, depth, rotation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    still = (0,)*5
    press = (0, 0, .09, 0, 0)
    opens = (0, 0, .09, .09, .09)
    cases = [
        ("approach_no_press", still, still, False, False, (), "contradicted", "contradicted"),
        ("press_and_release", press, still, False, False, (), "supported", "contradicted"),
        ("press_missing_peak", press, still, False, False, (2,), "unknown", "contradicted"),
        ("view_change_only", still, still, True, False, (), "contradicted", "contradicted"),
        ("same_press_new_view_and_light", press, still, True, True, (), "supported", "contradicted"),
        ("door_stays_open", opens, still, False, False, (), "supported", "supported"),
        ("same_open_new_view_and_light", opens, still, True, True, (), "supported", "supported"),
        ("rather_open_neighbor", still, opens, False, False, (), "contradicted", "contradicted"),
        ("same_open_final_occluded", opens, still, False, False, (4,), "supported", "unknown"),
    ]
    results = []
    for name, target, neighbor, camera, light, occlusion, event, terminal in cases:
        images = [render(i, target[i], neighbor[i], shift=np.array([.015*i, 0, 0]) if camera else np.zeros(3),
                         yaw=.04*i if camera else 0, illumination=.56 if light else 1,
                         occluded=i in occlusion) for i in range(5)]
        verdict = evaluate(images)
        expected = (event, terminal)
        actual = (verdict["event"], verdict["terminal_change"])
        if actual != expected:
            raise AssertionError((name, expected, actual))
        results.append({"case": name, "expected": dict(event=event, terminal_change=terminal),
                        "result": verdict})
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"{len(results)} RGB-D fixture cases passed")


if __name__ == "__main__":
    main()
