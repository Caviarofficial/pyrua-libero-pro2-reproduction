"""Compare appearance-only reacquisition against a sealed no-rebinding archive."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .effect_calibration_replay import RecordedCaptureAdapter
from .effect_pick_archive_shadow import replay
from .effect_reacquisition import patch_tracks, reacquire


class AppearanceShadowAdapter(RecordedCaptureAdapter):
    """A shadow-only diagnostic, with no planner or actuator integration."""

    def prepare(self, name, arguments, observation):
        self.shadow_diagnostics = {"appearance_checks": []}
        return super().prepare(name, arguments, observation)

    def displacements(self, packet, seed):
        values = super().displacements(packet, seed)
        record = dict(seed=list(seed), continuous_tracks=len(values))
        self.shadow_diagnostics["appearance_checks"].append(record)
        if len(values) >= 3:
            return values
        scaled = self.tracker.scaled_seed(seed)
        match = reacquire(self.frames, scaled)
        record["appearance"] = asdict(match)
        if match.pixel is None:
            return values
        start, end = patch_tracks(scaled, match.pixel)
        rebound = self.displacements_from_tracks(packet, start, end)
        record["appearance_tracks"] = len(rebound)
        return rebound


def controlled_appearance(seed):
    """Fixtures exercise optical ambiguity using independent generated textures."""
    rng = np.random.default_rng(seed)
    old = rng.integers(30, 225, (23, 23), dtype=np.uint8)
    similar = old.copy()
    similar[3:20, 3:20] = rng.integers(30, 225, (17, 17), dtype=np.uint8)
    previous, current, distraction = (32, 36), (82, 72), (96, 27)

    def frame(placements):
        image = np.full((116, 128), 52, dtype=np.uint8)
        for (x, y), pixels in placements:
            image[y - 11:y + 12, x - 11:x + 12] = pixels
        return image

    def sequence(before, after):
        return [frame(before), frame([]), frame([])] + [frame(after) for _ in range(3)]

    cases = (
        ("same_target_reappears", [(previous, old)], [(current, old)], current),
        ("target_with_similar_decoy", [(previous, old)], [(current, old), (distraction, similar)], current),
        ("only_similar_decoy", [(previous, old)], [(current, similar)], None),
        ("target_stays_occluded", [(previous, old)], [], None),
        ("visible_identical_instances", [(previous, old), (distraction, old)], [(current, old)], None),
        ("unseen_identical_replacement", [(previous, old)], [(current, old)], None),
    )
    return [
        dict(name=name, seed=seed, expected_pixel=expected,
             **asdict(reacquire(sequence(before, after), previous)))
        for name, before, after, expected in cases
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sealed", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controlled = [case for seed in (19, 27, 41) for case in controlled_appearance(seed)]
    archived = {}
    for path in args.sealed:
        sealed = path.read_bytes()
        rows = json.loads(sealed)
        rescored = [row | replay(row, row["pair_error_allowance_m"],
                                 adapter_type=AppearanceShadowAdapter) for row in rows]
        archived[path.name] = {
            "baseline_prediction_sha256": sha256(sealed).hexdigest(),
            "rows": [score | {"continuous_effect": row["effect"]}
                     for row, score in zip(rows, rescored, strict=True)],
        }
    args.output.write_text(json.dumps(dict(controlled=controlled, archived=archived), indent=2) + "\n")
    for case in controlled:
        print(case)
    for cohort in archived.values():
        for row in cohort["rows"]:
            print(row["suite"], row["seed"], row["variant"],
                  row["continuous_effect"]["verdict"], row["effect"]["verdict"],
                  row.get("appearance_checks", []))


if __name__ == "__main__":
    main()
