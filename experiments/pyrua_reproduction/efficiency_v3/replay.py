"""Exercise the admission state machine over the original episode logs in order."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from .accounting import reconcile
from .terminal import TerminalGate, TerminalReceipt


def read(path):
    with path.open() as source:
        yield from map(json.loads, source)


def episode_events(entry):
    path = Path(entry['episode'])
    observations = [
        row for row in read(path / 'pro2-events.jsonl')
        if row['event'] in {'observation', 'official_outcome', 'official_nonterminal_stop'}
    ]
    return observations, list(read(path.parent / 'requests.jsonl'))


def replay_episode(entry):
    return replay_events(entry, *episode_events(entry))


def replay_events(entry, observations, requests):
    closure = observations[-1]
    episode = entry['episode_id']
    if closure['episode_id'] != episode:
        raise ValueError('Archive episode mismatch')
    # The v3 adapter will supply IDs at receipt time. Historical observation
    # rows omit session IDs, so their scope is the containing episode log.
    session = closure['session_id']
    gate = TerminalGate(episode, session)
    admitted, usage = reconcile(requests)
    timeline = sorted(
        observations[:-1] + [r for r in requests if r['event'] in {'request_admitted', 'stream_closed'}],
        key=lambda r: r['time_unix'],
    )
    suppressed = set()
    forwarded = set()
    for row in timeline:
        kind = row['event']
        if kind == 'observation':
            terminal = TerminalReceipt(
                episode, session, row.get('request_id'), row['step'],
                row.get('terminated', False), row.get('truncated', False), row.get('success'),
            )
            # These are captured, matched RPC responses. Raw dispatch headers
            # are unavailable. Do not treat this as coverage of the live adapter.
            gate.observe(terminal, expected_request=row.get('request_id'))
        elif kind == 'request_admitted':
            action = gate.admit(row['index'])
            if action == 'forward':
                forwarded.add(row['index'])
            elif action == 'terminal':
                suppressed.add(row['index'])
            else:
                raise ValueError(f'Unexpected decision {action}')
        elif row['index'] in forwarded:
            gate.stream_closed(row['index'])
    if gate.receipt:
        official = TerminalReceipt(
            episode, session, closure['last_request_id'], closure['step_count'],
            closure['terminated'], closure['truncated'], closure['success'],
        )
        gate.tool_flushed()
        gate.planner_stopped()
        gate.host_closed()
        if not gate.verify_receipt(official):
            raise ValueError(f'Official closure mismatch for {episode}')
        gate.archived()
    if set(admitted) != forwarded | suppressed or forwarded & suppressed:
        raise ValueError('Request accounting mismatch')
    if any(usage.get(index) is None for index in admitted):
        raise ValueError('Archive usage missing')
    avoided = [usage[index] for index in suppressed]
    return {
        'episode': episode, 'phase': gate.phase.name,
        'success': entry['success'] == 'True',
        'retained': len(forwarded), 'suppressed': len(suppressed),
        'input_avoided': sum(item.input for item in avoided),
        'cached_avoided': sum(item.cached for item in avoided),
        'output_avoided': sum(item.output for item in avoided),
        'microdollars_avoided': sum(item.microdollars for item in avoided),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module', choices=['terminal', 'wire'], required=True)
    parser.add_argument('--arms', default='R,T,P,TP')
    parser.add_argument('--all', required=True, action='store_true')
    parser.add_argument('--offline', required=True, action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compact', type=Path, help='Replay portable, redacted terminal event data')
    args = parser.parse_args()
    if args.module == 'wire':
        if args.compact:
            parser.error('Compact input is supported for terminal replay only')
        if set(args.arms.split(',')) != {'R', 'T', 'P', 'TP'}:
            parser.error('Wire reconstruction audits the registered R,T,P,TP layouts')
        from .replay_wire import run
        run(args.output)
        return
    if args.compact:
        with gzip.open(args.compact, 'rt') as source:
            records = [json.loads(line) for line in source]
        rows = [replay_events(record['entry'], record['observations'], record['requests'])
                for record in records]
    else:
        reports = Path(__file__).resolve().parents[3] / 'reports/pyrua-pro2-plan'
        entries = list(read(reports / 'improvement/132动作证据时间线.jsonl'))[1:]
        rows = [replay_episode(entry) for entry in entries]
    totals = {key: sum(r[key] for r in rows) for key in rows[0] if key.endswith('avoided') or key in {'suppressed', 'retained'}}
    phases = dict(Counter(row['phase'] for row in rows))
    if phases != {'ARCHIVED': 130, 'RUNNING': 2} or totals['retained'] != 958 or totals['suppressed'] != 260:
        raise ValueError(f'Unexpected archive totals {phases} {totals}')
    if args.output:
        with args.output.open('x', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(dict(phases=phases, **totals)))


if __name__ == '__main__':
    main()
