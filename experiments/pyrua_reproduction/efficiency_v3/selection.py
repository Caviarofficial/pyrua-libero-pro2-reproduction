"""Bind the reviewed choice of K to the completed pilot report."""
import argparse
import hashlib
import json
from pathlib import Path

from .batch import digest


def verify_pilot(arm, report):
    if not report.get('runtime_locked'):
        raise ValueError('K requires a pilot from a runtime-locked batch')
    if arm == 'R':
        results = report.get('accepted_pairs') or {}
        complete = (report.get('stage') == 'exit' and results.get('all_pairs_completed') is True
                    and results.get('complete_pairs') == 2)
    elif arm in {'T', 'P', 'TP'}:
        results = report.get('factorial_comparisons') or {}
        complete = (report.get('stage') == 'ablation' and results.get('all_blocks_completed') is True
                    and results.get('complete_blocks') == 8 and arm in results.get('candidate_screen', {}))
    else:
        raise ValueError('Unregistered K arm')
    if not complete:
        raise ValueError('K requires complete registered pilot comparisons for the selected arm')


def load_selection(path):
    selected = json.loads(path.read_text())
    pilot = Path(selected['pilot_report']).resolve()
    if digest(pilot) != selected['pilot_report_sha256']:
        raise ValueError('Pilot report changed after K was selected')
    note = selected.get('decision_note')
    if not isinstance(note, str) or not note.strip():
        raise ValueError('Locking K requires a recorded review decision')
    verify_pilot(selected['arm'], json.loads(pilot.read_text()))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['R', 'T', 'P', 'TP'], required=True)
    parser.add_argument('--pilot-report', type=Path, required=True)
    parser.add_argument('--decision-note', required=True,
                        help='Record reviewed flips, cost and cache evidence and the basis for choosing the arm')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    pilot = args.pilot_report.resolve()
    if not args.decision_note.strip():
        parser.error('Provide a nonempty review decision')
    payload = pilot.read_bytes()
    verify_pilot(args.arm, json.loads(payload))
    selection = {'arm': args.arm, 'pilot_report': str(pilot),
                 'pilot_report_sha256': hashlib.sha256(payload).hexdigest(), 'decision_note': args.decision_note.strip()}
    with args.out.open('x') as target:
        json.dump(selection, target, ensure_ascii=False, indent=2)
        target.write('\n')


if __name__ == '__main__':
    main()
