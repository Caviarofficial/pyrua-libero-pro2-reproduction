"""Compare aggregate load with and without independent attribution and detachment."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from .effect_independent_relation import RelationObservation, independent_relation
from .effect_support_load import LoadSample, load_relation


CLOCK = "source_step"


def stable_window(rows, *, mass_load, known_target, certified_detached):
    observed = []
    diagnostic = []
    for row in rows:
        step = row["source_step"]
        record = LoadSample(
            row["support"], CLOCK, step, row["force_n"], 0.05 * mass_load
        )
        state, reason = load_relation(
            record,
            support=row["support"],
            clock=CLOCK,
            stamp=step,
            tare_n=row["tare_n"],
            empty_upper_n=0.15 * mass_load,
            expected_load_n=(0.7 * mass_load, 1.3 * mass_load),
            attribution="exclusive_target" if known_target else None,
        )
        attached_to = () if step in certified_detached else None
        observed.append(
            RelationObservation(
                "requested_item", row["support"], CLOCK, step, state, attached_to
            )
        )
        diagnostic.append(
            dict(
                step=step,
                load_relation=state,
                reason=reason,
                independently_detached=attached_to is not None,
            )
        )
    return dict(
        receipt=asdict(
            independent_relation(observed, minimum_duration=2, maximum_gap=1)
        ),
        trace=diagnostic,
    )


def counterexamples():
    def fixture(weights):
        return [
            dict(support="tray", source_step=i, force_n=w, tare_n=0.0)
            for i, w in enumerate(weights)
        ]

    cases = {
        "settled_known_target": (
            fixture([0.0, 0.2, 0.21, 0.2, 0.2]),
            True,
            set(range(5)),
            "supported",
        ),
        "unattributed_equal_mass": (
            fixture([0.0, 0.2, 0.21, 0.2, 0.2]),
            False,
            set(range(5)),
            "unknown",
        ),
        "matching_load_still_could_be_held": (
            fixture([0.0, 0.2, 0.21, 0.2, 0.2]),
            True,
            set(),
            "unknown",
        ),
        "brief_rim_contact": (
            fixture([0.0, 0.2, 0.0, 0.0, 0.0]),
            True,
            set(range(5)),
            "contradicted",
        ),
        "basket_displaced_after_load": (
            fixture([0.0, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0]),
            True,
            set(range(7)),
            "contradicted",
        ),
        "purposeful_load_but_missed_sample": (
            fixture([0.0, 0.2, 0.2, 0.2, 0.2])[:3]
            + fixture([0.0, 0.2, 0.2, 0.2, 0.2])[4:],
            True,
            set(range(5)),
            "unknown",
        ),
    }
    results = {}
    for name, (rows, attribution, free, expected) in cases.items():
        result = stable_window(
            rows, mass_load=0.2, known_target=attribution, certified_detached=free
        )
        assert result["receipt"]["current"]["verdict"] == expected, name
        results[name] = result
    assert (
        results["basket_displaced_after_load"]["receipt"]["first_regression_stamp"] == 6
    )
    stale = load_relation(
        LoadSample("tray", CLOCK, 1, 0.2, 0.01),
        support="tray",
        clock=CLOCK,
        stamp=2,
        tare_n=0.0,
        empty_upper_n=0.03,
        expected_load_n=(0.14, 0.26),
        attribution="exclusive_target",
    )
    assert stale == (None, "missing_or_unsynchronized_load")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("load_capture", type=Path)
    parser.add_argument("visible_clearance", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--equal-mass-decoys", type=Path)
    args = parser.parse_args()
    raw = args.load_capture.read_bytes()
    clearance = json.loads(args.visible_clearance.read_text())["rows"]
    cases = {}
    for key, data in json.loads(raw).items():
        separated = {
            int(step)
            for step, views in clearance[key]["samples"].items()
            if any(v["attached_to"] == [] for v in views.values())
        }
        rows = data["samples"]
        ids = {row["source_step"] for row in rows}
        assert ids == {int(step) for step in clearance[key]["samples"]}
        analyses = {}
        for mode, attribution, detached in (
            ("fixture_load_and_attachment", True, ids),
            ("declared_target_public_detachment", True, separated),
            ("unassigned_load_public_detachment", False, separated),
        ):
            analyses[mode] = stable_window(
                rows,
                mass_load=data["expected_n"],
                known_target=attribution,
                certified_detached=detached,
            )
        cases[key] = analyses
        print(
            key,
            [
                (
                    k,
                    v["receipt"]["current"]["verdict"],
                    v["receipt"]["first_established_stamp"],
                )
                for k, v in analyses.items()
            ],
        )
    decoy_results = {}
    if args.equal_mass_decoys:
        for scene, entry in json.loads(args.equal_mass_decoys.read_text()).items():
            samples = entry["samples"]
            detached = {r["source_step"] for r in samples}
            unassigned = stable_window(
                samples,
                mass_load=entry["expected_n"],
                known_target=False,
                certified_detached=detached,
            )
            falsely_assigned = stable_window(
                samples,
                mass_load=entry["expected_n"],
                known_target=True,
                certified_detached=detached,
            )
            assert unassigned["receipt"]["current"]["verdict"] == "unknown"
            assert falsely_assigned["receipt"]["current"]["verdict"] == "supported"
            decoy_results[scene] = dict(
                unassigned=unassigned["receipt"],
                incorrectly_attributed=falsely_assigned["receipt"],
            )
    args.output.write_text(
        json.dumps(
            dict(
                load_sha256=sha256(raw).hexdigest(),
                fixtures=counterexamples(),
                physical_decoys=decoy_results,
                cases=cases,
            ),
            indent=2,
        )
        + "\n"
    )
    for mode in next(iter(cases.values())):
        print(
            mode,
            Counter(r[mode]["receipt"]["current"]["verdict"] for r in cases.values()),
        )


if __name__ == "__main__":
    main()
