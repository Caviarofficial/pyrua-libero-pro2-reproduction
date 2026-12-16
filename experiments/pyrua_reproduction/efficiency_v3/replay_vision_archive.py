"""Replay the V eligibility rule on existing official disturbance timelines."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from struct import pack
from types import SimpleNamespace

from .replay import read
from .vision_pro2 import artifact_source


PRIMARY = 'agentview'


@dataclass
class FrameCounts:
    initial_eligible: int = 0
    moved_or_advanced: int = 0
    triggered: int = 0
    stale_after_trigger: int = 0
    resumed_after_freeze: int = 0
    frames_after_camera_move_event: int = 0
    same_artifact_refused_after_action: int = 0


class InitialArchive:
    """A stub state with the real stored initial PNG.

    Later history isn't read because the actual Pro2 adapter must decline all
    immutable-frame reuse after the first committed physical action.
    """
    def __init__(self, png):
        self.png = png
        self.accesses = 0

    def get(self, step):
        if step not in (-1, 0):
            raise AssertionError('Post-action records must never be consulted')
        self.accesses += 1
        return SimpleNamespace(step_idx=0)

    def load_bytes(self, image, *, step):
        if step != 0 or image != 'agentview_high.png':
            raise AssertionError('Only the registered initial image is eligible')
        return self.png


def proof_of_fallback(entry, episode, observations):
    image = episode / 'agentview_high.png/00.png'
    if not image.is_file():
        image = episode / 'agentview_high.png'
    if not image.is_file():
        return None
    initial = image.read_bytes()
    scope = SimpleNamespace(remote=SimpleNamespace(next_step_index=0, episode_id=entry['episode_id']),
                            observation={})
    state = InitialArchive(initial)
    source = artifact_source(scope, state, lambda *_: ('agentview_high.png', 'agentview_world_high.npz', ()),
                             model='archive-fixture', precision='none')
    counts = FrameCounts()
    first = observations[0]['frames']['agentview_calibration_depth']
    previous = first
    seen_freeze = False
    for row in observations:
        physical = row['step']
        origin = row['frames']['agentview_calibration_depth']
        frames = row.get('frames') or {}
        # Preserved frame counter is enough for this eligibility replay.
        # This stand-in is not a complete reconstruction of camera calibration.
        metadata = SimpleNamespace(tobytes=lambda row=origin: pack('<q', row))
        scope.remote.next_step_index = physical
        scope.observation = {'agentview_calibration_depth': metadata}
        eligible = source(PRIMARY, -1, png=initial)
        if physical == 0:
            assert eligible is not None and eligible.key.sequence == 0
            counts.initial_eligible += 1
        else:
            if eligible is not None:
                raise AssertionError(f'Cached initial image reused after action: {entry["episode_id"]}/{physical}')
            counts.moved_or_advanced += 1
            counts.same_artifact_refused_after_action += 1
        audit = row.get('audit') or {}
        trigger = audit.get('trigger_step')
        if trigger is not None and physical > trigger:
            counts.triggered += 1
            if entry['variant'] == 'D10':
                frozen = origin == previous or origin < physical - 1
                if frozen:
                    seen_freeze = True
                    counts.stale_after_trigger += 1
                elif seen_freeze:
                    counts.resumed_after_freeze += 1
            if entry['variant'] == 'D07' and origin > first:
                counts.frames_after_camera_move_event += int(any(
                    event.get('event') == 'dynamic_camera_offset' for event in audit.get('events', [])
                ))
        assert len(frames) >= 1
        previous = origin
    assert state.accesses == counts.initial_eligible == 1
    return asdict(counts)


def first_window(episode, observations):
    requests = [row for row in read(episode.parent / 'requests.jsonl') if row['event'] == 'request_admitted']
    start = requests[0]['time_unix']
    end = requests[1]['time_unix'] if len(requests) > 1 else float('inf')
    calls = [row for row in read(episode / 'calls.jsonl')
             if start <= row['started_at'] < end and row['tool'] == 'segment']
    times = [row['time_unix'] for row in observations]
    primary = 0
    for call in calls:
        if call['kwargs'].get('camera') != PRIMARY:
            continue
        primary += 1
        elapsed = call['started_at'] - start
        observed = bisect_right(times, call['started_at']) - 1
        at_start = bisect_right(times, start) - 1
        if (observed >= 0 and at_start >= 0
                and observations[observed]['step'] == observations[at_start]['step'] == 0
                and call['summary'].get('step') == 0):
            return 'eligible_first_turn', min(elapsed, call['elapsed_s'])
    if primary:
        return 'primary_query_after_action_or_unlinked', 0.
    return 'no_initial_primary_query', 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    reports = Path(__file__).resolve().parents[3] / 'reports/pyrua-pro2-plan'
    entries = list(read(reports / 'improvement/132动作证据时间线.jsonl'))[1:]
    rows, fixtures = [], []
    for entry in entries:
        episode = Path(entry['episode'])
        observations = [row for row in read(episode / 'pro2-events.jsonl') if row['event'] == 'observation']
        category, ceiling = first_window(episode, observations)
        rows.append({'episode': entry['episode_id'], 'suite': entry['suite'], 'variant': entry['variant'],
                     'first_turn': category, 'overlap_ceiling_seconds': round(ceiling, 6)})
        if entry['variant'] in {'D07', 'D10'}:
            result = proof_of_fallback(entry, episode, observations)
            if result:
                fixtures.append({'episode': entry['episode_id'], 'variant': entry['variant'], **result})
    target = args.output_dir or reports / 'efficiency-v3'
    target.mkdir(parents=True, exist_ok=True)
    with (target / 'vision-archive-windows.csv').open('x', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    totals = {}
    for variant in ('D07', 'D10'):
        found = [row for row in fixtures if row['variant'] == variant]
        totals[variant] = {'episodes': len(found), **{
            field: sum(row[field] for row in found) for field in asdict(FrameCounts())}}
    info = {
        'first_window_categories': Counter(row['first_turn'] for row in rows),
        'first_window_overlap_ceiling_seconds': sum(row['overlap_ceiling_seconds'] for row in rows),
        'disturbance_totals': totals, 'disturbed_episodes': fixtures,
        'scope': 'archived Pro2 step events and initial artifact; no encoding, network or model used',
    }
    with (target / 'vision-archive-replay.json').open('x') as output:
        json.dump(info, output, indent=2)
    print(json.dumps({k: v for k, v in info.items() if k != 'disturbed_episodes'}))


if __name__ == '__main__':
    main()
