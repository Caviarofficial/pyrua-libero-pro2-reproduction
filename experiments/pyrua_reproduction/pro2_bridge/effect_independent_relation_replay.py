"""Exercise the relation contract and audit available archive dwell evidence."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path

from .action_timeline import primitive_spans
from .effect_independent_relation import RelationObservation, independent_relation
from .effect_release_progress_audit import goals, motion_state
from .grasp_archive import jsonl


def fixture(samples):
    return [
        RelationObservation(
            "target", "support", "fixture_clock", i, relation, attachment
        )
        for i, (relation, attachment) in enumerate(samples)
    ]


def verify_examples():
    held = True, ("hand",)
    handed = True, ("left_hand", "right_hand")
    other_hand = True, ("right_hand",)
    free = True, ()
    slid = False, ()
    hidden = None, None
    no_attachment_observation = True, None
    histories = {
        "retained_at_region_boundary": (
            fixture([held] * 6),
            "contradicted",
            None,
            None,
        ),
        "verified_release": (fixture([held] * 2 + [free] * 5), "supported", 4, None),
        "release_then_slide": (
            fixture([held] * 2 + [free] * 3 + [slid] * 4),
            "contradicted",
            4,
            7,
        ),
        "visual_occlusion": (
            fixture([free] * 3 + [hidden] + [free]),
            "unknown",
            2,
            None,
        ),
        "unobserved_release": (
            fixture([no_attachment_observation] * 6),
            "unknown",
            None,
            None,
        ),
        "two_hand_transfer": (
            fixture([held] * 2 + [handed] * 2 + [other_hand] * 3),
            "contradicted",
            None,
            None,
        ),
        "short_contact_free_appearance": (
            fixture([held, held, free, free]),
            "unknown",
            None,
            None,
        ),
        "lost_frame_in_window": (
            fixture([free] * 4)[:1] + fixture([free] * 4)[2:],
            "unknown",
            None,
            None,
        ),
        "source_replayed": (
            fixture([free] * 3) + fixture([free] * 3)[-1:],
            "unknown",
            None,
            None,
        ),
        "reference_changed": (
            fixture([free] * 3) + [replace(fixture([free] * 4)[-1], reference="other")],
            "unknown",
            None,
            None,
        ),
    }
    evidence = {}
    for name, (samples, verdict, established, regressed) in histories.items():
        result = independent_relation(samples, minimum_duration=2, maximum_gap=1)
        assert (
            result.current.verdict,
            result.first_established_stamp,
            result.first_regression_stamp,
        ) == (verdict, established, regressed), name
        evidence[name] = asdict(result)
    return evidence


def observations_between(observations, target, predicate, start, end, *, optimistic):
    for step in range(start, end + 1):
        obs = observations[step]
        record = motion_state(obs).get("objects", {}).get(target)
        attached = (
            ("gripper",) if record and record["bilateral_gripper_contact"] else None
        )
        if optimistic and record is not None and attached is None:
            # Sensitivity only: bilateral contact absence is not independent support.
            attached = ()
        yield RelationObservation(
            target,
            predicate,
            "simulator_step",
            step,
            goals(obs).get(predicate),
            attached,
        )


def score(row):
    episode = Path(row["episode"])
    events = jsonl(episode / "pro2-events.jsonl")
    observations = {r["step"]: r for r in events if r["event"] == "observation"}
    motions = [span for span in primitive_spans(events) if span["end"] > span["start"]]
    results = []
    for release in row["releases"]:
        if not release["opened_with_goal_contact"]:
            continue
        start = release["first_aperture_increase_2mm"]
        end = release["boundary"]
        for relation in release["judge_goals"]:
            predicate = relation["predicate"]
            target = predicate.split(":")[1]
            samples = {
                label: list(
                    observations_between(
                        observations,
                        target,
                        predicate,
                        start,
                        end,
                        optimistic=optimistic,
                    )
                )
                for label, optimistic in (
                    ("strict_missing_attachment", False),
                    ("optimistic_bilateral_proxy", True),
                )
            }
            first_true = next(
                (
                    sample.stamp
                    for sample in samples["strict_missing_attachment"]
                    if sample.in_relation
                ),
                None,
            )
            results.append(
                dict(
                    predicate=predicate,
                    start=start,
                    end=end,
                    step_count_in_window=end - start + 1,
                    terminal_window=end == row["steps"],
                    subsequent_motion=next(
                        (span["name"] for span in motions if span["start"] >= end), None
                    ),
                    first_true=first_true,
                    observed_in_short_window=(
                        relation["stable_in_following_window"]
                        or relation["after_20_steps_or_tool_return"]
                    ),
                    receipts={
                        name: {
                            str(duration): asdict(
                                independent_relation(
                                    seq, minimum_duration=duration, maximum_gap=1
                                )
                            )
                            for duration in (1, 2, 4, 8)
                        }
                        for name, seq in samples.items()
                    },
                )
            )
    return {
        k: row[k] for k in ("episode_id", "suite", "task", "seed", "variant", "success")
    } | {"windows": results}


def verify_physics(rows):
    checks = []
    for row in rows:
        samples = [
            RelationObservation(
                "placed_body",
                "target_region",
                "fixture_step",
                sample["step"],
                sample["success"],
                (),
            )
            for sample in row["samples"]
        ]
        first = row["first_satisfied"]
        initial = (
            independent_relation(
                samples[: first + 1], minimum_duration=2, maximum_gap=1
            )
            if first is not None
            else None
        )
        sustained = independent_relation(samples, minimum_duration=2, maximum_gap=1)
        if initial is not None:
            assert initial.current.verdict == "unknown"
        assert sustained.current.verdict == (
            "supported" if row["final_satisfied"] else "contradicted"
        )
        if row["relocation_step"] is not None:
            assert first is not None and sustained.first_established_stamp is None
        checks.append(
            {
                key: row[key]
                for key in (
                    "task",
                    "seed",
                    "case",
                    "first_satisfied",
                    "relocation_step",
                    "final_satisfied",
                )
            }
            | dict(
                attachment_assumption="declared_unheld_fixture",
                first_hit=asdict(initial) if initial else None,
                full_window=asdict(sustained),
            )
        )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--physics-fixture", type=Path)
    args = parser.parse_args()
    fixtures = verify_examples()
    rows = [score(row) for row in jsonl(args.archive_audit)]
    windows = [x for row in rows for x in row["windows"]]
    physics = (
        verify_physics(json.loads(args.physics_fixture.read_text()))
        if args.physics_fixture
        else []
    )
    args.output.write_text(
        json.dumps(dict(fixtures=fixtures, physics=physics, rows=rows), indent=2) + "\n"
    )
    print("fixtures", len(fixtures), "episodes", len(rows), "windows", len(windows))
    print(
        "terminal predicate first true",
        Counter(
            x["end"] - x["first_true"]
            for x in windows
            if x["terminal_window"] and x["first_true"] is not None
        ),
    )
    for mode in ("strict_missing_attachment", "optimistic_bilateral_proxy"):
        for dwell in (1, 2, 4, 8):
            print(
                mode,
                dwell,
                Counter(
                    x["receipts"][mode][str(dwell)]["current"]["verdict"]
                    for x in windows
                ),
            )


if __name__ == "__main__":
    main()
