"""Track a visible camera freeze through a motion hold without simulator labels."""

from math import dist


class CameraFreezePause:
    """Latch after repeated identical dual views during measured arm motion."""

    def __init__(self, *, minimum_repeats=3, minimum_motion_m=.003):
        if minimum_repeats < 1 or minimum_motion_m <= 0:
            raise ValueError("Expected positive freeze detection thresholds")
        self.minimum_repeats = minimum_repeats
        self.minimum_motion_m = minimum_motion_m
        self.previous_pair = None
        self.previous_step = None
        self.run_start = None
        self.repeats = 0
        self.frozen_pair = None

    @property
    def paused(self):
        return self.frozen_pair is not None

    def observe(self, step, image_pair, eef_xyz):
        if self.previous_step == step:
            return None
        if self.previous_step is not None and step < self.previous_step:
            raise ValueError("Observations must be delivered in execution order")
        if (len(image_pair) != 2 or any(value is None for value in image_pair)
                or eef_xyz is None):
            self.previous_pair = self.previous_step = self.run_start = None
            self.repeats = 0
            return None
        pair = tuple(image_pair)
        position = tuple(eef_xyz)
        successive = self.previous_step is not None and step == self.previous_step + 1
        if not successive or self.previous_pair != pair:
            self.repeats = 0
            self.run_start = position
        else:
            self.repeats += 1
        self.previous_pair, self.previous_step = pair, step
        if self.paused:
            # A one-camera change cannot establish that both policy inputs have recovered.
            if successive and all(a != b for a, b in zip(pair, self.frozen_pair, strict=True)):
                self.frozen_pair = None
                self.repeats = 0
                self.run_start = position
                return "both_views_changed"
        elif (self.repeats >= self.minimum_repeats
              and dist(self.run_start, position) >= self.minimum_motion_m):
            self.frozen_pair = pair
            return "freeze_detected_during_motion"
        return None
