"""Evaluate a limited visible-marker relation on public RGB-D only."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from .effect_flow import track_history
from .effect_independent_relation import RelationObservation, independent_relation
from .effect_rgbd_replay import unproject


MIN_DURATION = 2
CALIBRATION_MARGIN_M = 0.004


def local_surface(pixels, packet, center_pixel):
    """Keep initial anchor neighbors that lie on its visible depth surface."""
    center = unproject(packet, center_pixel)
    if center is None:
        return np.zeros(len(pixels), dtype=bool)
    camera_center = np.linalg.solve(packet["pose"], np.r_[center, 1.0])
    angular_sampling = camera_center[2] / min(packet["k"][0, 0], packet["k"][1, 1])
    points = np.array(
        [
            p if p is not None else [np.nan] * 3
            for p in (unproject(packet, pixel) for pixel in pixels)
        ]
    )
    ray_span = np.linalg.norm(pixels - center_pixel, axis=1)
    # Allow sloped local surfaces while excluding depth jumps into the background.
    keep = (
        np.linalg.norm(points - center, axis=1)
        <= 3 * angular_sampling * ray_span + CALIBRATION_MARGIN_M
    )
    return keep


def visible_point(tracks, packet, seed, initial=None):
    start, end = tracks
    if initial is not None:
        start = np.rint(start).astype(int)
        if len(start) < 3:
            return None
        keep = local_surface(start, initial, np.asarray(seed))
        end = end[keep]
    points = [
        p
        for pixel in np.unique(np.rint(end).astype(int), axis=0)
        if (p := unproject(packet, pixel)) is not None and np.isfinite(p).all()
    ]
    if len(points) < 3:
        return None
    center = np.median(points, axis=0)
    spread = np.max(np.linalg.norm(points - center, axis=1))
    return center, spread


def bounds(target, rim):
    """Bound signed distance of a visible marker from an observed gravity-plane rim."""
    point, point_error = target
    polygon = np.array([p for p, _ in rim])
    xy = polygon[:, :2]
    edge = np.roll(xy, -1, axis=0) - xy
    following = np.roll(edge, -1, axis=0)
    cross = edge[:, 0] * following[:, 1] - edge[:, 1] * following[:, 0]
    # Do not sort the vertices after tracking: a crossed track is a missing rim.
    if not (np.min(cross) > 0 or np.max(cross) < 0):
        return None
    shape = xy.astype(np.float32)
    distance = cv2.pointPolygonTest(shape, tuple(float(x) for x in point[:2]), True)
    loose_error = point_error + max(error for _, error in rim) + CALIBRATION_MARGIN_M
    if abs(distance) <= loose_error:
        value = None
    else:
        value = distance > 0
    return value, float(distance), float(loose_error)


def shadow(captures, binding, *, restrict_start_surface=False):
    paths = sorted(captures.glob("*.npz"))
    frames, observations, diagnostics = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as packet:
            frames.append(cv2.cvtColor(packet["rgb"], cv2.COLOR_RGB2GRAY))
    seeds = [binding["target"], *binding["rim"]]
    tracks = [track_history(frames, seed) for seed in seeds]
    initial = None
    for path, *tracks_at_frame in zip(paths, *tracks, strict=True):
        with np.load(path, allow_pickle=False) as packet:
            step = int(packet["source_step"])
            if restrict_start_surface and initial is None:
                initial = {k: packet[k] for k in ("depth", "near", "far", "pose", "k")}
            target, *rim = [
                visible_point(track, packet, seed, initial)
                for track, seed in zip(tracks_at_frame, seeds, strict=True)
            ]
            estimate = (
                bounds(target, rim)
                if target is not None and all(p is not None for p in rim)
                else None
            )
        relation = None if estimate is None else estimate[0]
        observations.append(
            RelationObservation(
                "visible_marker", "bound_rim", "source_step", step, relation, None
            )
        )
        diagnostics.append(
            dict(
                step=step,
                target_available=target is not None,
                target_error_m=None
                if target is None
                else float(target[1] + CALIBRATION_MARGIN_M),
                rim_vertices=sum(p is not None for p in rim),
                relation=relation,
                margin_m=None if estimate is None else estimate[1],
                error_m=None if estimate is None else estimate[2],
                target_xyz_m=target[0].tolist() if target is not None else None,
                reference_xyz_m=np.mean([p[0] for p in rim], axis=0).tolist()
                if all(p is not None for p in rim)
                else None,
            )
        )
    # Fixture unheld is explicitly stipulated only in this comparison. The
    # RGB-D-only ledger never substitutes an empty attachment observation.
    fixture = [
        RelationObservation(s.entity, s.reference, s.clock, s.stamp, s.in_relation, ())
        for s in observations
    ]
    return dict(
        samples=diagnostics,
        fixture_attachment_assumption=asdict(
            independent_relation(fixture, minimum_duration=MIN_DURATION, maximum_gap=1)
        ),
        rgbd_only=asdict(
            independent_relation(
                observations, minimum_duration=MIN_DURATION, maximum_gap=1
            )
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("bindings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--restrict-start-surface", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    binding = json.loads(args.bindings.read_text())
    result = {
        name: {"initial_binding": seeds}
        | shadow(
            args.captures / name,
            seeds,
            restrict_start_surface=args.restrict_start_surface,
        )
        for name, seeds in binding.items()
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, row in result.items():
        print(
            name,
            row["samples"][-1],
            row["fixture_attachment_assumption"]["current"]["verdict"],
        )


if __name__ == "__main__":
    main()
