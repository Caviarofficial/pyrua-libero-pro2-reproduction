"""Convert delivered Pro2.0 frames into bound landmark evidence."""

from math import hypot, isfinite
import logging

import numpy as np

from .client import LiberoEnv
from .effect_flow import track_correspondences
from .effect_landmark_probe import BoundLandmarkObservation, LandmarkBinding
from .effect_receipt import RelativeSample
from .effect_shadow import RelativeEffectRequest, UnavailableEffectRequest
from .freshness_bridge import capture_clock
from .sensor import camera_frame

logger = logging.getLogger(__name__)


class EffectCaptureEnv(LiberoEnv):
    """Observe already delivered frames without affecting the action or return."""

    effect_binding = None

    def step(self, action):
        result = super().step(action)
        if self.effect_binding is not None:
            self.effect_binding.capture(self.observation)
        return result


def delivered_packet(observation, camera, *, policy, receipt_step):
    rgb, depth, meta = camera_frame(observation, camera, policy=policy)
    if meta["frame_step"] != capture_clock(receipt_step):
        return None
    return {"rgb": rgb, "depth": depth, "k": meta["intrinsic_K"],
            "pose": meta["extrinsic_cam2world"], "near": meta["depth_near"],
            "far": meta["depth_far"], "source_step": meta["frame_step"]}


class Pro2LandmarkAdapter:
    """Bind one explicitly declared call and require fresh capture on each side."""

    def __init__(self, *, binding, tool, camera, policy, receipt_step, seed_observation, matching_width=None):
        self.tool = tool
        self.camera = camera
        self.policy = policy
        self.receipt_step = receipt_step
        packet = self.packet(seed_observation)
        if packet is None:
            raise ValueError("Landmark seed requires a current delivered frame")
        self.tracker = BoundLandmarkObservation(binding, packet, matching_width=matching_width)

    def packet(self, observation):
        return delivered_packet(observation, self.camera, policy=self.policy,
                                receipt_step=self.receipt_step())

    def prepare(self, name, arguments, observation):
        if name != self.tool:
            return None
        packet = self.packet(observation)
        binding = self.tracker.binding
        if packet is None:
            return UnavailableEffectRequest(binding.entity, binding.reference, "stale_pre_dispatch_capture")
        request = self.tracker.prepare(packet)
        return request if request is not None else UnavailableEffectRequest(
            binding.entity, binding.reference, "missing_pre_dispatch_landmark")

    def observe(self, request, observation):
        packet = self.packet(observation)
        return self.tracker.observe(packet)[0] if packet is not None else None


class ContinuousPro2LandmarkAdapter(Pro2LandmarkAdapter):
    """Measure displacement using per-point RGB tracks and endpoint RGB-D."""

    capture_error = None

    def prepare(self, name, arguments, observation):
        packet = self.packet(observation)
        binding = self.tracker.binding
        if packet is None:
            return UnavailableEffectRequest(binding.entity, binding.reference, "stale_pre_dispatch_capture")
        self.initial_packet = packet
        self.frames = [self.tracker.gray(packet)]
        self.last_stamp = packet["source_step"]
        points = [self.tracker.point(packet, self.tracker.scaled_seed(seed))
                  for seed in (binding.entity_seed, binding.reference_seed)]
        if any(point is None or not np.isfinite(point).all() for point in points):
            return UnavailableEffectRequest(binding.entity, binding.reference, "invalid_bound_depth")
        sample = RelativeSample(binding.entity, binding.reference, "source_step",
                                float(self.last_stamp), tuple(points[0] - points[1]), binding.error_m)
        return RelativeEffectRequest(sample, binding.minimum_m, binding.expected_change, binding.direction)

    def capture(self, observation):
        if self.capture_error is not None:
            return
        packet = self.packet(observation)
        if packet is None or packet["source_step"] != self.last_stamp + 1:
            self.capture_error = "nonconsecutive_source_capture"
            self.frames.clear()
            return
        if packet["rgb"].shape[:2] != self.tracker.shape:
            self.capture_error = "capture_resolution_changed"
            self.frames.clear()
            return
        self.frames.append(self.tracker.gray(packet))
        self.last_stamp = packet["source_step"]

    def displacements(self, packet, seed):
        start, end = track_correspondences(self.frames, self.tracker.scaled_seed(seed))
        return self.displacements_from_tracks(packet, start, end)

    def displacements_from_tracks(self, packet, start, end):
        values = []
        for a, b in zip(start, end):
            first = self.tracker.point(self.initial_packet, a)
            last = self.tracker.point(packet, b)
            if first is not None and last is not None and np.isfinite((first, last)).all():
                values.append(last - first)
        return np.asarray(values)

    def observe(self, request, observation):
        binding = self.tracker.binding
        if self.capture_error is not None:
            return UnavailableEffectRequest(binding.entity, binding.reference, self.capture_error)
        packet = self.packet(observation)
        if packet is None or len(self.frames) < 2 or packet["source_step"] != self.last_stamp:
            return UnavailableEffectRequest(binding.entity, binding.reference, "missing_continuous_window")
        target = self.displacements(packet, binding.entity_seed)
        reference = self.displacements(packet, binding.reference_seed)
        if min(len(target), len(reference)) < 3:
            return UnavailableEffectRequest(binding.entity, binding.reference, "insufficient_surviving_tracks")
        relative = (target[:, None] - reference[None, :]).reshape(-1, 3)
        delta = np.median(relative, axis=0)
        spread = np.linalg.norm(relative - delta, axis=1).max()
        return RelativeSample(binding.entity, binding.reference, "source_step",
                              float(self.last_stamp), tuple(request.before.xyz_m + delta),
                              float(binding.error_m + spread))


class OneShotEffectBinding:
    """Accept task-independent landmark declarations from an opted-in caller."""

    def __init__(self, env):
        self.env = env
        self.pending = None
        self.active = None

    def step(self):
        return self.env.remote.next_step_index

    def frame(self, camera="agentview"):
        packet = delivered_packet(self.env.observation, camera, policy=False, receipt_step=self.step())
        return None if packet is None else int(packet["source_step"])

    def declare(self, tool, entity, reference, entity_pixel, reference_pixel, *, frame,
                minimum_m, expected_change, camera="agentview", direction=None):
        """Pixels are (column,row) in the current high-resolution RGB view."""
        self.pending = None
        if not isinstance(expected_change, bool) or not isfinite(minimum_m) or minimum_m <= 0:
            raise ValueError("Declare a finite positive threshold and a Boolean expected change")
        if not all(isinstance(value, str) and 0 < len(value) <= 80 for value in (tool, entity, reference)):
            raise ValueError("Tool, entity and reference must be nonempty identifiers")
        if entity == reference:
            raise ValueError("Target and reference must differ")
        if direction is not None:
            direction = tuple(float(value) for value in direction)
            if len(direction) != 3 or not all(isfinite(value) for value in direction) or not hypot(*direction):
                raise ValueError("A direction must be a finite nonzero vector in the fixed reference axes")
        packet = delivered_packet(self.env.observation, camera, policy=False, receipt_step=self.step())
        if packet is None or packet["source_step"] != frame:
            return False
        height, width = packet["depth"].shape[:2]
        for col, row in (entity_pixel, reference_pixel):
            if type(col) is not int or type(row) is not int or not (0 <= col < width and 0 <= row < height):
                raise ValueError("Landmark pixels must be integer coordinates within the declared image")
        binding = LandmarkBinding(entity, reference, tuple(entity_pixel), tuple(reference_pixel),
                                  .015, float(minimum_m), expected_change, direction)
        adapter_type = ContinuousPro2LandmarkAdapter if isinstance(self.env, EffectCaptureEnv) else Pro2LandmarkAdapter
        self.pending = (self.step(), adapter_type(
            binding=binding, tool=tool, camera=camera, policy=False,
            receipt_step=self.step, seed_observation=self.env.observation,
            matching_width=256 if width >= 1024 else None))
        return True

    def clear(self):
        self.pending = self.active = None

    def prepare(self, name, arguments, observation):
        self.active = None
        if self.pending is None:
            return None
        step, adapter = self.pending
        if step != self.step():
            self.pending = None
            return None
        if name != adapter.tool:
            return None
        self.pending = None
        request = adapter.prepare(name, arguments, observation)
        if not isinstance(request, UnavailableEffectRequest):
            self.active = adapter
        return request

    def capture(self, observation):
        if isinstance(self.active, ContinuousPro2LandmarkAdapter):
            try:
                self.active.capture(observation)
            except Exception:
                self.active.capture_error = "invalid_intermediate_capture"
                logger.exception("Effect observation unavailable")

    def observe(self, request, observation):
        adapter, self.active = self.active, None
        return adapter.observe(request, observation)
