"""Run the frozen continuous measurement on first-pick windows in archived episodes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from .effect_calibration_replay import RecordedCaptureAdapter
from .effect_landmark_probe import LandmarkBinding
from .effect_pro2_rgbd import delivered_packet
from .effect_receipt import Effect
from .effect_shadow import UnavailableEffectRequest, assess_request
from .grasp_archive import jsonl
from .grasp_development_probe import packet


def video_rgb(bgr):
    return cv2.cvtColor(cv2.resize(bgr[:, ::-1], (256, 256)), cv2.COLOR_BGR2RGB)


def replay(row, pair_error, *, adapter_type=RecordedCaptureAdapter):
    folder = Path(row["episode"])
    first, last = row["start"], row["end"]
    observations = {
        item["step"]: item.get("frames", {}).get("agentview_calibration_depth")
        for item in jsonl(folder / "pro2-events.jsonl") if item["event"] == "observation"
    }

    def unavailable(reason):
        return dict(effect=asdict(Effect("unknown", reason)))

    if any(observations.get(step) != step - 1 for step in range(first, last + 1)):
        return unavailable("nonconsecutive_source_capture")
    metadata = {json.loads(p.read_text())["frame_step"]: p
                for p in sorted((folder / "agentview_metadata.json").glob("*.json"))}
    if any(step - 1 not in metadata for step in (first, last)):
        return unavailable("missing_rgbd_endpoint")

    def load(step):
        path = metadata[step - 1]
        return delivered_packet(packet(folder, path.stem, json.loads(path.read_text())),
                                "agentview", policy=False, receipt_step=step)

    start, end = load(first), load(last)
    binding = LandmarkBinding("requested_object", "fixed_visual_reference",
                              tuple(row["target_pixel"]), tuple(row["reference_pixel"]),
                              pair_error / 2, .02, True, (0., 0., 1.))
    adapter = adapter_type(binding=binding, tool="pi0_pick", camera="agentview",
                           policy=False, receipt_step=None, seed_observation=start)
    request = adapter.prepare("pi0_pick", {}, start)
    if isinstance(request, UnavailableEffectRequest):
        return unavailable(request.reason)
    video = cv2.VideoCapture(str(folder / "episode.mp4"))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, first - 1)
        checks = []
        for step in range(first, last + 1):
            ok, bgr = video.read()
            if not ok:
                return unavailable("missing_intermediate_video")
            rgb = video_rgb(bgr)
            if step in (first, last):
                rgbd = start if step == first else end
                checks.append(float(np.abs(rgb.astype(float) - rgbd["rgb"]).mean()))
            if step > first:
                adapter.capture(end if step == last else dict(rgb=rgb, source_step=step - 1))
    finally:
        video.release()
    observed = adapter.observe(request, end)
    return dict(effect=asdict(assess_request(request, observed, first - 1)),
                request=asdict(request), observation=asdict(observed),
                rgb_endpoint_mae=checks, **getattr(adapter, "shadow_diagnostics", {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())
    pair_error = json.loads(args.calibration.read_text())["correction_bound_m"]
    result = [row | dict(pair_error_allowance_m=pair_error) | replay(row, pair_error) for row in rows]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result:
        print(row["suite"], row["seed"], row["variant"], row["effect"])


if __name__ == "__main__":
    main()
