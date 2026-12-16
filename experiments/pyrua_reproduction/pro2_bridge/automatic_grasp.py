"""Observe grasp phases from stepwise policy RGB-D."""

import cv2
import numpy as np

from .container_geometry import mask_cloud
from .grasp_short_probe import projected_tip
from .opening_track_probe import locate
from .reprojection_grasp import compare_grasp_projection, grasp_anchor
from .sensor import camera_frame


class AutomaticGrasp:
    """Read-only monitor with no access to outcome, contact or event metadata."""

    def __init__(self, segment, record, *, sample_stride=2, noise_m=.008, track_empty_stop=False):
        if sample_stride < 1 or noise_m <= 0:
            raise ValueError("Invalid grasp observation settings")
        self.segment = segment
        self.record = record
        self.sample_stride = sample_stride
        self.noise_m = noise_m
        self.track_empty_stop = track_empty_stop
        self.segment_calls = 0
        self.phase = "open"
        self._clear()

    def _clear(self):
        self.anchor = self.template = self.pixel = self.low_z = self.last_step = None
        self.co_motion_steps = 0
        self.empty_stop_streak = 0
        self.empty_stop_step = None

    def at_empty_stop(self, step):
        return self.empty_stop_step == step and self.empty_stop_streak >= 3

    def _announce(self, phase, step, reason, **fields):
        if phase != self.phase:
            self.phase = phase
            self.record(dict(event="grasp_phase", phase=phase, step=step, reason=reason, **fields))

    def _segment(self, rgb, point):
        self.segment_calls += 1
        return self.segment(rgb, point=list(point), min_score=.2)

    def _acquire(self, observation, rgb, meta, step):
        try:
            r, c = projected_tip(observation, meta, extension_m=-.008)
        except ValueError:
            return
        h, w = rgb.shape[:2]
        if not (5 <= r < h - 5 and 5 <= c < w - 5):
            return
        result = self._segment(rgb, (r, c))
        if not result.found or not .0002 < np.mean(result.mask) < .045:
            return
        anchor = grasp_anchor(observation, result.mask)
        if anchor is None:
            return
        self.anchor = anchor
        self.template = cv2.cvtColor(rgb[r-5:r+5, c-5:c+5], cv2.COLOR_RGB2GRAY)
        self.pixel = (r, c)
        self._announce("tracking", step, "visible_compact_instance_at_projected_tip",
                       initial_source=meta["frame_step"], point=[r, c], points=len(anchor.xyz))

    def _loss_evidence(self, observation, rgb, meta, step):
        try:
            tip = projected_tip(observation, meta)
        except ValueError:
            return
        # Searching around the projected anchor keeps distant clutter out. A
        # match and a metric downward displacement are both needed to say lost.
        score, r, c = locate(self.template, rgb, tip, max_offset_px=24)
        if score < .68:
            return
        result = self._segment(rgb, (r, c))
        if not result.found or not .0002 < np.mean(result.mask) < .045:
            return
        cloud = mask_cloud(observation, "agentview", result.mask, policy=True)
        if len(cloud) < 25:
            return
        delta = float(np.median(cloud[:, 2]) - np.median(self.anchor.xyz[:, 2]))
        if delta < -2 * self.noise_m:
            self._announce("lost", step, "target_fell_after_co_motion", target_dz=delta,
                           image_match=score, point=[r, c])

    def update(self, observation, action, step):
        if action[6] < 0:
            self._announce("open", step, "opening_action_requested")
            self._clear()
            return self.phase
        if action[6] == 0 or self.phase in {"lost", "empty"}:
            return self.phase
        z = float(observation["robot0_eef_pos"][2])
        if self.low_z is None:
            self.low_z = z
            self._announce("closed", step, "close_requested")
        self.low_z = min(self.low_z, z)
        q = observation["robot0_gripper_qpos"]
        aperture = abs(float(q[0] - q[1]))
        previously_held = self.phase in {"held", "held_unverified"}
        if (self.track_empty_stop and not previously_held
                and z - self.low_z >= .02 and aperture < .003
                and camera_frame(observation, "agentview", policy=True)[2]["frame_step"]
                == max(0, step - 1)):
            self.empty_stop_streak = (
                self.empty_stop_streak + 1 if self.empty_stop_step == step - 1 else 1
            )
            self.empty_stop_step = step
        else:
            self.empty_stop_streak = 0
            self.empty_stop_step = None
        if z - self.low_z >= .006 and aperture < .003 and not previously_held:
            self.co_motion_steps = 0
            self._announce("closed_unverified", step, "aperture_at_empty_jaw_extreme",
                           aperture_m=aperture)
            return self.phase
        if z - self.low_z < .006 and not previously_held:
            return self.phase
        stride = self.sample_stride if self.phase == "held" else 1
        if self.last_step is not None and step - self.last_step < stride:
            return self.phase
        rgb, _, meta = camera_frame(observation, "agentview", policy=True)
        if meta["frame_step"] != max(0, step - 1):
            return self.phase
        self.last_step = step
        if self.anchor is None:
            self._acquire(observation, rgb, meta, step)
            return self.phase
        scores = compare_grasp_projection(self.anchor, observation, depth_tol=self.noise_m)
        if scores is None:
            return self.phase
        self.record(dict(event="grasp_projection_sample", step=step, phase=self.phase, **scores))
        held, static, rise = (scores[key] for key in ("held_score", "static_score", "eef_dz"))
        if previously_held:
            if held < .35:
                self._announce("held_unverified", step, "projected_held_surface_not_visible", **scores)
                self._loss_evidence(observation, rgb, meta, step)
            elif held >= .7:
                self._announce("held", step, "projected_held_surface_visible", **scores)
        elif rise >= .008 and held >= .7 and held - static > .2:
            self.co_motion_steps += 1
            if self.co_motion_steps >= 2:
                self._announce("held", step, "two_projected_co_motion_observations", **scores)
        elif rise >= .024 and static >= .65 and static - held > .25:
            self._announce("empty", step, "anchored_surface_remained_on_support", **scores)
        elif rise >= .008:
            self.co_motion_steps = 0
        return self.phase
