"""Opt-in capture of policy-visible observations for candidate replay."""

from pathlib import Path

import numpy as np


class VisualArchive:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(exist_ok=False)

    def save(self, observation, step, request_id):
        # Preserve the native row order. sensor.camera_frame is the only decoder.
        keys = {"robot0_eef_pos", "robot0_eef_quat_xyzw", "robot0_gripper_qpos"}
        for camera in ("agentview", "robot0_eye_in_hand"):
            keys.update(f"{camera}_policy_{part}"
                        for part in ("image", "depth", "calibration_depth"))
        data = {key: np.asarray(observation[key]) for key in sorted(keys)}
        if any(value.dtype.hasobject for value in data.values()):
            raise ValueError("Visual archive only accepts numeric observation arrays")
        target = self.directory / f"{step:04d}.npz"
        pending = target.with_suffix(".pending")
        with pending.open("xb") as stream:
            np.savez_compressed(stream, **data, observation_step=step,
                                request_id=request_id or "")
        pending.replace(target)
