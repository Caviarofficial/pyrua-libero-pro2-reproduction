"""Replay the original D18 archive using pre-bound landmarks and an explicit error allowance."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import cv2
from .grasp_development_probe import packet
from .effect_pro2_rgbd import delivered_packet
from .effect_calibration_replay import RecordedCaptureAdapter
from .effect_landmark_probe import LandmarkBinding
from .effect_shadow import assess_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_index", type=Path)
    parser.add_argument("endpoints", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    pair_error = (
        json.loads(args.calibration.read_text())["correction_bound_m"]
        if args.calibration is not None
        else 0.03
    )
    with args.archive_index.open() as stream:
        timeline = {row["episode_id"]: row for line in stream
                    if "episode_id" in (row := json.loads(line))}
    result = []
    for row in json.loads(args.endpoints.read_text()):
        folder = Path(timeline[row["episode"]]["episode"])
        first, last = row["samples"]
        source_meta = {
            json.loads(p.read_text())["frame_step"]: p
            for p in (folder / "agentview_metadata.json").glob("*.json")
        }

        def get_packet(s):
            path = source_meta[s["step"] - 1]
            return delivered_packet(
                packet(folder, path.stem, json.loads(path.read_text())),
                "agentview",
                policy=False,
                receipt_step=s["step"],
            )

        start, end = get_packet(first), get_packet(last)
        reference = (144, 110) if row["task"] == "1" else (92, 134)
        binding = LandmarkBinding(
            "bound_object",
            "stationary_package",
            tuple(first["pixel"]),
            reference,
            pair_error / 2,
            0.02,
            True,
            (0, 0, 1),
        )
        adapter = RecordedCaptureAdapter(
            binding=binding,
            tool="pi0_pick",
            camera="agentview",
            policy=False,
            receipt_step=None,
            seed_observation=start,
        )
        request = adapter.prepare("pi0_pick", {}, start)
        cap = cv2.VideoCapture(str(folder / "episode.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first["step"] - 1)
        ok, _ = cap.read()
        assert ok
        for step in range(first["step"] + 1, last["step"] + 1):
            ok, bgr = cap.read()
            assert ok
            if step == last["step"]:
                adapter.capture(end)
            else:
                rgb = cv2.cvtColor(
                    cv2.resize(bgr[:, ::-1], (256, 256)), cv2.COLOR_BGR2RGB
                )
                adapter.capture(dict(rgb=rgb, source_step=step - 1))
        cap.release()
        observed = adapter.observe(request, end)
        effect = assess_request(request, observed, first["step"] - 1)
        record = {k: row[k] for k in ("episode", "task", "seed", "condition")} | {
            "test_kind": "archive_rgb_video_with_original_rgbd_endpoints",
            "pair_error_allowance_m": pair_error,
            "pre_effect": asdict(request),
            "post_effect": asdict(observed),
            "verdict": asdict(effect),
            "tracks": {
                name: len(adapter.displacements(end, seed))
                for name, seed in (("target", first["pixel"]), ("reference", reference))
            },
        }
        print(
            row["task"],
            row["seed"],
            row["condition"],
            effect.verdict,
            effect.reason,
            effect.signed_change_m,
            record["tracks"],
            flush=True,
        )
        result.append(record)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
