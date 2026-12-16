"""Replay independent attachment clearance from visual landmarks and public proprioception."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .effect_attachment_clearance import (
    Clearance,
    Envelope,
    EnvelopeObservation,
    certify_unheld,
)
from .effect_independent_relation import RelationObservation, independent_relation


FRAME = "sim_world"
CLOCK = "source_step"
EEF_MARGIN_M = 0.004


def regression_examples():
    def sample(x):
        return EnvelopeObservation(
            FRAME, CLOCK, 11, (Envelope((x, 0.0, 0.0), 0.10, 0.01),)
        )

    target, near, far = sample(0.0), sample(0.12), sample(0.36)
    cases = {
        "both_clear": certify_unheld(
            target, {"left": far, "right": far}, ("left", "right")
        ),
        "another_hand_remains": certify_unheld(
            target, {"left": far, "right": near}, ("left", "right")
        ),
        "missing_hand": certify_unheld(target, {"left": far}, ("left", "right")),
        "unsynchronized": certify_unheld(
            target, {"left": replace(far, stamp=10)}, ("left",)
        ),
        "different_frame": certify_unheld(
            target, {"left": replace(far, frame="other")}, ("left",)
        ),
        "boundary_uncertain": certify_unheld(
            target, {"left": sample(0.211)}, ("left",)
        ),
    }
    assert cases["both_clear"].attached_to == ()
    assert all(
        result.attached_to is None
        for name, result in cases.items()
        if name != "both_clear"
    )
    return {k: asdict(v) for k, v in cases.items()}


def effector_envelope(raw, profile):
    limits = np.asarray(profile["public_slider_ranges"])
    slider = np.asarray(raw["gripper_qpos"])
    if slider.shape != limits[:, 0].shape or not np.isfinite(slider).all():
        return None
    if np.any(slider < limits[:, 0] - 1e-6) or np.any(slider > limits[:, 1] + 1e-6):
        return None
    quat = np.asarray(raw["eef_quat"])
    if not np.isfinite(quat).all() or not 0.99 <= np.linalg.norm(quat) <= 1.01:
        return None
    rotation = Rotation.from_quat(quat)
    center = np.asarray(raw["eef_pos"])
    return EnvelopeObservation(
        FRAME,
        CLOCK,
        raw["source_step"],
        tuple(
            Envelope(
                tuple(rotation.apply(v["center_m"]) + center),
                v["radius_m"],
                EEF_MARGIN_M,
            )
            for v in profile["local_spheres"]
        ),
    )


def target_envelope(row, profile):
    if row["target_xyz_m"] is None:
        return None
    return EnvelopeObservation(
        FRAME,
        CLOCK,
        row["step"],
        (
            Envelope(
                tuple(row["target_xyz_m"]),
                profile["target_diameter_m"],
                row["target_error_m"],
            ),
        ),
    )


def score(row, proprio, profile):
    if profile.get("attachment_kind") != "contact_required":
        raise ValueError("Separation proof requires contact-based grasping")
    sensors = {}
    observations = []
    for a, b, dual in zip(
        row["oblique"]["samples"],
        row["side"]["samples"],
        row["dual"]["samples"],
        strict=True,
    ):
        stamp = dual["step"]
        assert a["step"] == b["step"] == stamp
        raw = proprio.get(stamp)
        geometry = effector_envelope(raw, profile) if raw else None
        targets = [target_envelope(view, profile) for view in (a, b)]
        consistent = True
        if all(targets):
            first, second = (target.volumes[0] for target in targets)
            distance = np.linalg.norm(np.asarray(first.center_m) - second.center_m)
            consistent = (
                distance
                <= profile["target_diameter_m"] + first.error_m + second.error_m
            )
        views = {}
        for name, target in zip(("oblique", "side"), targets, strict=True):
            if geometry is None:
                value = Clearance(None, "missing_or_uncalibrated_proprioception")
            elif not consistent:
                value = Clearance(None, "cross_view_positions_disagree")
            else:
                value = certify_unheld(
                    target, {profile["effector"]: geometry}, (profile["effector"],)
                )
            views[name] = value
        detached = () if any(v.attached_to == () for v in views.values()) else None
        observations.append(
            RelationObservation(
                "bound_target",
                "bound_rim",
                CLOCK,
                stamp,
                dual["complementary"],
                detached,
            )
        )
        sensors[stamp] = dict(
            oblique=asdict(views["oblique"]), side=asdict(views["side"])
        )
    return dict(
        samples=sensors,
        final=asdict(
            independent_relation(observations, minimum_duration=2, maximum_gap=1)
        ),
        detached_samples=sum(x.attached_to == () for x in observations),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("proprioception", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.predictions.read_bytes()
    profiles = json.loads(args.profile.read_text())
    rows = {}
    for key, prediction in json.loads(raw).items():
        with (args.proprioception / key / "proprioception.jsonl").open() as stream:
            proprio = {
                r["source_step"]: r for line in stream if (r := json.loads(line))
            }
        rows[key] = score(prediction, proprio, profiles[key.split("-", 1)[0]])
    args.output.write_text(
        json.dumps(
            dict(
                fixtures=regression_examples(),
                prediction_sha256=sha256(raw).hexdigest(),
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    for k, r in rows.items():
        print(k, r["detached_samples"], r["final"]["current"]["verdict"])
    print(Counter(r["final"]["current"]["verdict"] for r in rows.values()))


if __name__ == "__main__":
    main()
